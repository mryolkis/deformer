use super::*;

impl Gpu {
    // Encoder convolutions use NCHW. The decoder specifies the layout for backward data.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv(
        &self,
        x: &Bf,
        name: &str,
        shape: [usize; 4],
        filter: [usize; 3],
        stride: usize,
        pad: [usize; 2],
        transposed: Option<cudnnTensorFormat_t>,
    ) -> Result<Bf> {
        let transpose = transposed.is_some();
        let layout = transposed.unwrap_or(NCHW);
        let [n, ci, h, t] = shape;
        let [co, kh, kw] = filter;
        ensure!(x.len() == n * ci * h * t);
        let kernel = if transpose {
            [ci, co, kh, kw]
        } else {
            [co, ci, kh, kw]
        };
        let w = self.b(&format!("{name}.weight"), kernel.iter().product())?;
        let oh = if transpose {
            (h - 1) * stride + kh
        } else {
            (h + 2 * pad[0] - kh) / stride + 1
        };
        let ot = if transpose {
            t + kw - 1
        } else {
            t + 2 * pad[1] - kw + 1
        };
        // Both convolutions use beta = 0 and write the entire output.
        let mut y = unsafe { self.stream.alloc::<B>(n * co * oh * ot)? };
        let mut conv = self.dnn.create_conv2d::<f32>(
            pad.map(|v| v as i32),
            [stride as i32, 1],
            [1, 1],
            cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
        )?;
        conv.set_math_type(cudnnMathType_t::CUDNN_TENSOR_OP_MATH)?;
        let src = self
            .dnn
            .create_4d_tensor::<B>(layout, shape.map(|v| v as i32))?;
        let dst = self
            .dnn
            .create_4d_tensor::<B>(layout, [n, co, oh, ot].map(|v| v as i32))?;
        let weight = self
            .dnn
            .create_4d_filter::<B>(layout, kernel.map(|v| v as i32))?;
        let mut packed;
        let w = if layout == NHWC {
            ensure!([kh, kw] == [3, 1]);
            let n = w.len();
            packed = unsafe { self.stream.alloc::<B>(n)? };
            run!(
                self,
                "filter_nhwc",
                blocks(n),
                256,
                w,
                &mut packed,
                &(co as u32),
                &(n as u32)
            );
            &packed
        } else {
            w
        };
        if transpose {
            let op = ConvBackwardData {
                conv: &conv,
                dx: &dst,
                w: &weight,
                dy: &src,
            };
            let algo = cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
            let size = op.get_workspace_size(algo)?;
            let mut work = unsafe { self.stream.alloc::<u8>(size.max(1))? };
            unsafe { op.launch(algo, Some(&mut work), (B::ONE, B::ZERO), &mut y, w, x) }?;
        } else {
            let op = ConvForward {
                conv: &conv,
                x: &src,
                w: &weight,
                y: &dst,
            };
            let algo = op.pick_algorithm()?;
            let size = op.get_workspace_size(algo)?;
            let mut work = unsafe { self.stream.alloc::<u8>(size.max(1))? };
            unsafe { op.launch(algo, Some(&mut work), (B::ONE, B::ZERO), x, w, &mut y) }?;
        }
        Ok(y)
    }
    fn bias(&self, x: &mut Bf, p: &str, c: usize, inner: usize) -> Result<()> {
        let n = x.len();
        run!(
            self,
            "bias_add",
            blocks(n),
            256,
            x,
            self.b(&format!("{p}.bias"), c)?,
            &(n as u32),
            &(c as u32),
            &(inner as u32)
        );
        Ok(())
    }
    fn down(&self, x: &Bf, i: usize, j: usize) -> Result<Bf> {
        let p = format!("encoder.{i}.band_convs.{j}");
        let ci = self.cfg.dims[i];
        let c = self.cfg.dims[i + 1];
        let f: usize = self.bands[i].before.iter().sum();
        let start = self.bands[i].before[..j].iter().sum::<usize>();
        let n = self.bands[i].before[j];
        let m = self.bands[i].after[j];
        let stride = [1, 4, 16][j];
        let kh = [3, 4, 16][j];
        let width = (m - 1) * stride + kh;
        let left = (width - n) / 2;
        ensure!(x.len() == ci * f * self.t);
        let mut band = unsafe { self.stream.alloc::<B>(ci * width * self.t)? };
        run!(
            self,
            "band_in",
            blocks(band.len()),
            256,
            x,
            &mut band,
            &(ci as u32),
            &(f as u32),
            &(start as u32),
            &(n as u32),
            &(left as u32),
            &(width as u32)
        );
        let y = self.conv(
            &band,
            &p,
            [1, ci, width, self.t],
            [c, kh, 1],
            stride,
            [0, 0],
            None,
        )?;
        drop(band);
        let mut out = unsafe { self.stream.alloc(y.len())? };
        run!(
            self,
            "band_out",
            blocks(y.len()),
            256,
            &y,
            &mut out,
            self.b(&format!("{p}.bias"), c)?,
            &(c as u32),
            &(m as u32)
        );
        Ok(out)
    }
    fn group(&self, x: &Bf, p: &str, c: usize, swish: bool) -> Result<Bf> {
        let n = x.len();
        ensure!(n % (c * self.t) == 0);
        let mut y = unsafe { self.stream.alloc(n)? };
        run!(
            self,
            "group_norm",
            n / (c * self.t),
            if c * self.t < 512 { 32 } else { 512 },
            x,
            self.f(&format!("{p}.weight"), c)?,
            self.f(&format!("{p}.bias"), c)?,
            &mut y,
            &(c as u32),
            &u32::from(swish)
        );
        Ok(y)
    }
    fn mix(&self, mut x: Bf, i: usize, j: usize) -> Result<Bf> {
        let f = self.bands[i].after[j];
        let c = self.cfg.dims[i + 1];
        let h = c / 4;
        for l in 0..(3 - j) {
            let p = format!("encoder.{i}.band_mixers.{j}.layers.{l}");
            let a = self.group(&x, &format!("{p}.norm_in"), c, false)?;
            let pair = self.conv(
                &a,
                &format!("{p}.expand"),
                [f, c, 1, self.t],
                [2 * h, 1, 3],
                1,
                [0, 1],
                None,
            )?;
            drop(a);
            let count = f * h * self.t;
            let mut gated = unsafe { self.stream.alloc::<B>(count)? };
            run!(
                self,
                "glu",
                blocks(count),
                256,
                &pair,
                self.b(&format!("{p}.expand.bias"), h * 2)?,
                &mut gated,
                &(count as u32),
                &(h as u32)
            );
            drop(pair);
            let mut d = unsafe { self.stream.alloc::<B>(count)? };
            run!(
                self,
                "depthwise",
                blocks(count),
                256,
                &gated,
                self.b(&format!("{p}.depthwise.weight"), h * 3)?,
                self.b(&format!("{p}.depthwise.bias"), h)?,
                &mut d,
                &(count as u32),
                &(h as u32)
            );
            drop(gated);
            let gated = self.group(&d, &format!("{p}.norm_hidden"), h, true)?;
            drop(d);
            let proj = self.conv(
                &gated,
                &format!("{p}.project"),
                [f, h, 1, self.t],
                [c, 1, 1],
                1,
                [0, 0],
                None,
            )?;
            run!(
                self,
                "skip_add",
                blocks(proj.len()),
                256,
                &mut x,
                &proj,
                self.b(&format!("{p}.project.bias"), c)?,
                &(proj.len() as u32),
                &(c as u32)
            );
        }
        Ok(x)
    }
    pub(super) fn encode(&self, x: Bf, i: usize, output: &mut Bf) -> Result<Bf> {
        let f = self.bands[i].after.iter().sum::<usize>();
        let c = self.cfg.dims[i + 1];
        let mut skip = unsafe { self.stream.alloc::<B>(c * f * self.t)? };
        let mut offset = 0;
        for (j, m) in self.bands[i].after.into_iter().enumerate() {
            let out = self.mix(self.down(&x, i, j)?, i, j)?;
            run!(
                self,
                "insert_band",
                blocks(out.len()),
                256,
                &out,
                &mut skip,
                &(c as u32),
                &(f as u32),
                &(m as u32),
                &(offset as u32)
            );
            offset += m;
        }
        drop(x);
        let p = format!("encoder.{i}.merge");
        let mut next = self.conv(&skip, &p, [1, c, f, self.t], [c, 3, 3], 1, [1, 1], None)?;
        // All stems reuse this channels-last copy of the skip.
        self.transpose(skip.as_view(), output.as_view_mut(), c)?;
        self.bias(&mut next, &p, c, f * self.t)?;
        Ok(next)
    }
}
