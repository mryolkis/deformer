#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use deformer::{
    DEFAULT_BATCH_SIZE, Format, Job, MAX_BATCH_SIZE, MODELS, Message, Progress, STEMS, prepare_cuda,
};
use eframe::egui::{self, Button, Color32 as Color, Frame, RichText as Text, Stroke, Ui, vec2};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;

const BG: Color = Color::from_rgb(15, 18, 25);
const CARD: Color = Color::from_rgb(25, 30, 40);
const BORDER: Color = Color::from_rgb(48, 56, 71);
const MUTED: Color = Color::from_rgb(159, 172, 194);
const MINT: Color = Color::from_rgb(108, 232, 199);
const INK: Color = Color::from_rgb(232, 238, 248);
const ERROR: Color = Color::from_rgb(255, 148, 143);

const LABELS: [(&str, &str); 12] = [
    ("Drums", "Ударные"),
    ("Bass", "Бас"),
    ("Vocals", "Вокал"),
    ("Piano", "Фортепиано"),
    ("Acoustic guitar", "Акуст. гитара"),
    ("Electric guitar", "Электрогитара"),
    ("Winds", "Духовые"),
    ("Pitched percussion", "Тон. перкуссия"),
    ("Keys", "Клавишные"),
    ("Sitar", "Ситар"),
    ("Effects", "Эффекты"),
    ("Strings", "Струнные"),
];
const NAMES: [&str; 4] = ["DeFormer-S", "DeFormer-M", "Paper", "Paper + Adv"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Language {
    English,
    Russian,
}

impl Language {
    fn text<'a>(self, english: &'a str, russian: &'a str) -> &'a str {
        match self {
            Self::English => english,
            Self::Russian => russian,
        }
    }

    fn message(self, message: &Message) -> &str {
        self.text(
            &message.english,
            message.russian.as_deref().unwrap_or(&message.english),
        )
    }

    fn system() -> Self {
        #[cfg(windows)]
        // The low ten bits of a Windows LANGID identify the primary language.
        let russian = unsafe { windows_sys::Win32::Globalization::GetUserDefaultUILanguage() }
            & 0x3ff
            == 0x19;
        #[cfg(target_os = "linux")]
        let russian = ["LC_ALL", "LC_MESSAGES", "LANG"]
            .into_iter()
            .filter_map(|name| std::env::var(name).ok())
            .find(|value| !value.is_empty())
            .is_some_and(|locale| locale.split(['_', '-', '.', '@']).next() == Some("ru"));
        if russian {
            Self::Russian
        } else {
            Self::English
        }
    }

    fn path() -> Option<PathBuf> {
        #[cfg(windows)]
        let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        #[cfg(target_os = "linux")]
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".config")));
        Some(
            base.filter(|p| p.is_absolute())?
                .join("DeFormer")
                .join("language"),
        )
    }

    fn load(path: &Path) -> Option<Self> {
        match std::fs::read_to_string(path).ok()?.trim() {
            "en" => Some(Self::English),
            "ru" => Some(Self::Russian),
            _ => None,
        }
    }

    fn save(self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.text("en", "ru"))
    }
}

fn error_message(error: anyhow::Error) -> Message {
    let english = format!("{error:#}");
    // Keep diagnostics from the driver or OS in both languages.
    let russian = error.downcast_ref::<Message>().and_then(|message| {
        let detail = english.strip_prefix(&message.english)?;
        Some(format!("{}{detail}", message.russian.as_deref()?))
    });
    Message { english, russian }
}

enum Event {
    Progress(Progress),
    Done(Result<(), Message>),
}

struct App {
    language: Language,
    job: Job,
    selected: [bool; 12],
    worker: Option<mpsc::Receiver<Event>>,
    preparing: bool,
    cancel: Arc<AtomicBool>,
    status: Message,
    fraction: f32,
    error: bool,
    completed: bool,
}

impl App {
    fn new(ctx: &egui::Context, language: Language) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.override_text_color = Some(INK);
        visuals.panel_fill = BG;
        visuals.window_fill = CARD;
        visuals.extreme_bg_color = BG;
        visuals.widgets.inactive.bg_fill = BORDER;
        visuals.widgets.hovered.bg_fill = Color::from_rgb(60, 73, 91);
        visuals.selection.bg_fill = Color::from_rgb(34, 80, 74);
        visuals.selection.stroke.color = MINT;
        visuals.hyperlink_color = MINT;
        ctx.set_visuals(visuals);
        ctx.style_mut(|s| {
            s.spacing.item_spacing = vec2(10., 8.);
            s.spacing.interact_size.y = 28.;
            s.spacing.button_padding = vec2(10., 6.);
            for font in s.text_styles.values_mut() {
                font.size = 15.;
            }
        });
        Self {
            language,
            job: Job {
                inputs: vec![],
                ckpt: "s".into(),
                out: "separated".into(),
                stems: vec![],
                exclude: vec![],
                mix: false,
                format: Format::Wav,
                batch_size: DEFAULT_BATCH_SIZE,
                overlap: 0.5,
                overwrite: false,
            },
            selected: [true; 12],
            worker: None,
            preparing: false,
            cancel: Arc::default(),
            status: Message::default(),
            fraction: 0.,
            error: false,
            completed: false,
        }
    }

    fn prepare(&mut self, ctx: &egui::Context) {
        self.preparing = true;
        self.start(ctx.clone());
    }

    fn start(&mut self, ctx: egui::Context) {
        let job = if self.preparing {
            None
        } else {
            self.job.stems = STEMS
                .iter()
                .zip(self.selected)
                .filter(|(_, on)| *on)
                .map(|(&s, _)| s.to_owned())
                .collect();
            Some(self.job.clone())
        };
        let (tx, rx) = mpsc::channel();
        self.worker = Some(rx);
        self.cancel = Arc::default();
        let cancel = self.cancel.clone();
        self.status = Message::new("Preparing…", "Подготовка…");
        self.fraction = 0.;
        self.error = false;
        self.completed = false;
        thread::spawn(move || {
            let report = |p| {
                let _ = tx.send(Event::Progress(p));
                ctx.request_repaint();
            };
            let result = match job {
                Some(job) => job.run(&cancel, report),
                None => prepare_cuda(&cancel, report),
            }
            .map_err(error_message);
            let _ = tx.send(Event::Done(result));
            ctx.request_repaint();
        });
    }

    fn update_progress(&mut self, ctx: &egui::Context) {
        while let Some(rx) = &self.worker {
            match rx.try_recv() {
                Ok(Event::Progress(p)) => {
                    self.status = p.message;
                    self.fraction = p.fraction;
                }
                Ok(Event::Done(result)) => {
                    self.worker = None;
                    self.completed = result.is_ok() && !self.preparing;
                    match result {
                        Ok(()) if self.preparing => {
                            self.preparing = false;
                            self.status = Message::default();
                            self.fraction = 0.;
                        }
                        Ok(()) => {
                            self.status =
                                Message::new("Done. Files saved.", "Готово. Файлы сохранены")
                        }
                        Err(_) if self.cancel.load(Ordering::Relaxed) => {
                            self.status = if self.preparing {
                                Message::new("CUDA setup stopped", "Установка CUDA остановлена")
                            } else {
                                Message::new("Processing stopped", "Обработка остановлена")
                            }
                        }
                        Err(e) => {
                            self.status = e;
                            self.error = true;
                        }
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.worker = None;
                    self.status = Message::new(
                        "Processing failed. Check the model file and available GPU memory.",
                        "Ошибка вычисления. Проверьте файл модели и доступную память.",
                    );
                    self.error = true;
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(300));
                    break;
                }
            }
        }
    }

    fn add_files(&mut self, files: Vec<PathBuf>) {
        for file in files {
            if !self.job.inputs.contains(&file) {
                self.job.inputs.push(file);
            }
        }
        self.completed = false;
        if !self.preparing {
            self.status = Message::default();
        }
    }

    fn inputs(&mut self, ui: &mut Ui) {
        let lang = self.language;
        let empty = self.job.inputs.is_empty();
        let title = if empty {
            lang.text("Drop audio files here", "Перетащите музыку сюда")
                .into()
        } else {
            format!(
                "{} · {}",
                lang.text("Input files", "Файлы для обработки"),
                self.job.inputs.len()
            )
        };
        let details = if empty {
            "WAV, FLAC, MP3, OGG, M4A".into()
        } else {
            self.job
                .inputs
                .iter()
                .filter_map(|p| p.file_name())
                .map(|s| s.to_string_lossy())
                .collect::<Vec<_>>()
                .join("   /   ")
        };
        let hover = ui.input(|i| !i.raw.hovered_files.is_empty());
        panel()
            .stroke(Stroke::new(1_f32, if hover { MINT } else { BORDER }))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width(ui.available_width() - if empty { 163. } else { 262. });
                        ui.label(Text::new(title).size(18.).strong());
                        ui.add(
                            egui::Label::new(Text::new(&details).size(14.).color(MUTED)).truncate(),
                        )
                        .on_hover_text(&details);
                    });
                    if !empty && ui.button(lang.text("Clear", "Очистить")).clicked() {
                        self.job.inputs.clear();
                        if !self.preparing {
                            self.status = Message::default();
                        }
                        self.completed = false;
                    }
                    if ui
                        .add_sized(
                            [144., 38.],
                            Button::new(
                                Text::new(if empty {
                                    lang.text("+  Choose files", "+  Выбрать файлы")
                                } else {
                                    lang.text("+  Add files", "+  Добавить")
                                })
                                .color(MINT),
                            ),
                        )
                        .clicked()
                        && let Some(files) = rfd::FileDialog::new()
                            .set_title(lang.text("Choose audio files", "Выберите аудиофайлы"))
                            .add_filter(
                                lang.text("Audio", "Аудио"),
                                &["wav", "flac", "mp3", "ogg", "m4a", "aac"],
                            )
                            .pick_files()
                    {
                        self.add_files(files);
                    }
                });
            });
    }

    fn settings(&mut self, ui: &mut Ui) {
        let lang = self.language;
        heading(ui, lang.text("Settings", "Параметры"));
        ui.add_space(3.);
        caption(ui, lang.text("Output mode", "Режим сохранения"));
        let width = (ui.available_width() - 10.) / 2.;
        ui.horizontal(|ui| {
            for (mix, label) in [
                (false, lang.text("Separate stems", "По дорожкам")),
                (true, lang.text("Mix", "Микс")),
            ] {
                let active = self.job.mix == mix;
                let button = Button::new(Text::new(label).color(if active { BG } else { INK }))
                    .min_size(vec2(width, 34.))
                    .corner_radius(6)
                    .fill(if active { MINT } else { BORDER });
                if ui.add(button).clicked() {
                    self.job.mix = mix;
                    self.completed = false;
                    if !self.preparing {
                        self.status = Message::default();
                    }
                }
            }
        });
        caption(ui, lang.text("Model", "Модель"));
        let model = MODELS
            .iter()
            .position(|(id, _, _)| self.job.ckpt == Path::new(id));
        let current = model
            .map(|i| NAMES[i])
            .unwrap_or_else(|| {
                self.job
                    .ckpt
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(lang.text("File", "Файл"))
            })
            .to_owned();
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("model")
                .width(ui.available_width() - 89.)
                .truncate()
                .selected_text(&current)
                .show_ui(ui, |ui| {
                    for (i, (id, _, _)) in MODELS.iter().enumerate() {
                        ui.selectable_value(&mut self.job.ckpt, PathBuf::from(id), NAMES[i]);
                    }
                });
            if ui
                .button(lang.text("File…", "Файл…"))
                .on_hover_text(lang.text("Open a local .pt model", "Открыть локальную модель .pt"))
                .clicked()
                && let Some(pt) = rfd::FileDialog::new()
                    .set_title(lang.text("Open a DeFormer model", "Открыть модель DeFormer"))
                    .add_filter("DeFormer", &["pt"])
                    .pick_file()
            {
                self.job.ckpt = pt;
            }
        });
        let hint = if let Some(i) = model {
            if Path::new("models").join(MODELS[i].1).is_file() {
                lang.text("Model available locally", "Модель на диске")
                    .into()
            } else {
                let size = [184, 610, 623, 623][i];
                match lang {
                    Language::English => format!("Downloads {size} MB on first use"),
                    Language::Russian => format!("При первом запуске загрузится {size} МБ"),
                }
            }
        } else {
            self.job.ckpt.display().to_string()
        };
        ui.add(egui::Label::new(Text::new(&hint).color(MUTED).size(13.)).truncate())
            .on_hover_text(&hint);
        ui.add_space(3.);
        ui.columns(2, |cols| {
            let ui = &mut cols[0];
            caption(ui, lang.text("Device", "Устройство"));
            ui.label("NVIDIA CUDA");
            let ui = &mut cols[1];
            caption(ui, lang.text("Format", "Формат"));
            let wav = lang.text("WAV · 32-bit", "WAV · 32 бит");
            let flac = lang.text("FLAC · 24-bit", "FLAC · 24 бит");
            egui::ComboBox::from_id_salt("format")
                .width(ui.available_width())
                .selected_text(if self.job.format == Format::Wav {
                    wav
                } else {
                    flac
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.job.format, Format::Wav, wav);
                    ui.selectable_value(&mut self.job.format, Format::Flac, flac);
                });
        });
        ui.add_space(3.);
        caption(ui, lang.text("Output folder", "Папка для сохранения"));
        ui.horizontal(|ui| {
            let path = self.job.out.display().to_string();
            if ui
                .add_sized(
                    [ui.available_width(), 32.],
                    Button::new(format!("{}     {path}", lang.text("Browse…", "Выбрать…")))
                        .truncate(),
                )
                .on_hover_text(&path)
                .clicked()
                && let Some(folder) = rfd::FileDialog::new()
                    .set_title(
                        lang.text("Choose an output folder", "Выберите папку для сохранения"),
                    )
                    .pick_folder()
            {
                self.job.out = folder;
                self.completed = false;
            }
        });
        ui.checkbox(
            &mut self.job.overwrite,
            lang.text("Overwrite existing files", "Заменять существующие файлы"),
        );
        let batch_help = lang.text(
            "Each built-in model uses 4-second windows. Larger batches use more GPU memory. \
             The batch size is reduced automatically when memory is limited.",
            "У встроенных моделей одно окно длится 4 с. Чем больше окон обрабатывается вместе, \
             тем больше нужно видеопамяти. При нехватке памяти размер пакета уменьшается.",
        );
        egui::CollapsingHeader::new(lang.text("Advanced", "Дополнительно"))
            .id_salt("advanced")
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(lang.text("Overlap", "Перекрытие"));
                    ui.add(
                        egui::DragValue::new(&mut self.job.overlap)
                            .speed(0.01)
                            .range(0.0..=0.99),
                    );
                    ui.label(lang.text("Windows per batch", "Окон в пакете"));
                    ui.add(
                        egui::DragValue::new(&mut self.job.batch_size).range(1..=MAX_BATCH_SIZE),
                    )
                    .on_hover_text(batch_help);
                });
            });
    }

    fn stems(&mut self, ui: &mut Ui) {
        let lang = self.language;
        let count = self.selected.iter().filter(|&&b| b).count();
        ui.horizontal(|ui| {
            heading(ui, lang.text("Stems", "Дорожки"));
            ui.label(Text::new(format!("{count} / 12")).color(MUTED));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .link(if count == 12 {
                        lang.text("Deselect all", "Снять все")
                    } else {
                        lang.text("Select all", "Выбрать все")
                    })
                    .clicked()
                {
                    self.selected.fill(count != 12);
                }
            });
        });
        ui.add_space(7.);
        let width = (ui.available_width() - 10.) / 2.;
        for row in 0..6 {
            ui.horizontal(|ui| {
                for i in [2 * row, 2 * row + 1] {
                    let on = self.selected[i];
                    let (rect, res) =
                        ui.allocate_exact_size(vec2(width, 42.), egui::Sense::click());
                    if res.clicked() {
                        self.selected[i] = !on;
                        if !self.preparing {
                            self.status = Message::default();
                        }
                        self.completed = false;
                    }
                    let hovered = res.hovered();
                    res.on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text(STEMS[i]);
                    let paint = ui.painter();
                    let fill = if on { Color::from_rgb(30, 53, 55) } else { BG };
                    paint.rect(
                        rect,
                        7,
                        fill,
                        Stroke::new(
                            1_f32,
                            if hovered {
                                MINT
                            } else if on {
                                Color::from_rgb(47, 93, 88)
                            } else {
                                BORDER
                            },
                        ),
                        egui::StrokeKind::Inside,
                    );
                    let center = rect.left_center() + vec2(20., 0.);
                    let box_rect = egui::Rect::from_center_size(center, vec2(16., 16.));
                    paint.rect(
                        box_rect,
                        4,
                        if on { MINT } else { BG },
                        Stroke::new(1_f32, if on { MINT } else { MUTED }),
                        egui::StrokeKind::Inside,
                    );
                    if on {
                        paint.add(egui::Shape::line(
                            vec![
                                center + vec2(-4., 0.),
                                center + vec2(-1., 3.),
                                center + vec2(4., -3.),
                            ],
                            Stroke::new(2_f32, BG),
                        ));
                    }
                    let (english, russian) = LABELS[i];
                    paint.text(
                        center + vec2(17., 0.),
                        egui::Align2::LEFT_CENTER,
                        lang.text(english, russian),
                        egui::FontId::proportional(14.5),
                        if on { INK } else { MUTED },
                    );
                }
            });
        }
        ui.add_space(4.);
        caption(
            ui,
            if self.job.mix {
                lang.text(
                    "One mix of the selected stems",
                    "Один файл из отмеченных дорожек",
                )
            } else {
                lang.text(
                    "One file per selected stem",
                    "Отдельный файл для каждой дорожки",
                )
            },
        );
    }

    fn footer(&mut self, ui: &mut Ui) {
        let lang = self.language;
        let busy = self.worker.is_some();
        let ready = !self.job.inputs.is_empty() && self.selected.iter().any(|&v| v);
        if busy {
            ui.add(
                egui::ProgressBar::new(self.fraction)
                    .desired_height(5.)
                    .fill(MINT)
                    .animate(true),
            );
        }
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.set_width(ui.available_width() - 228.);
                if self.completed
                    && ui
                        .link(lang.text("Open output folder", "Открыть папку результата"))
                        .clicked()
                {
                    let opener = if cfg!(windows) {
                        "explorer"
                    } else if cfg!(target_os = "macos") {
                        "open"
                    } else {
                        "xdg-open"
                    };
                    if let Ok(path) = self.job.out.canonicalize() {
                        let _ = std::process::Command::new(opener).arg(path).spawn();
                    }
                }
                let status = if !self.status.english.is_empty() {
                    lang.message(&self.status)
                } else if self.job.inputs.is_empty() {
                    lang.text(
                        "Add an audio file to get started",
                        "Добавьте аудиофайл для начала работы",
                    )
                } else if !ready {
                    lang.text("Select at least one stem", "Выберите хотя бы одну дорожку")
                } else if self.job.mix {
                    lang.text(
                        "One mix will be saved per input file",
                        "Микс сохранится в одном файле для каждого трека",
                    )
                } else {
                    lang.text("Ready to separate", "Всё готово к разделению")
                };
                ui.label(
                    Text::new(status)
                        .size(14.)
                        .color(if self.error { ERROR } else { MUTED }),
                );
            });
            if busy {
                let stopped = self.cancel.load(Ordering::Relaxed);
                if ui
                    .add_enabled(
                        !stopped,
                        Button::new(if stopped {
                            lang.text("Stopping…", "Остановка…")
                        } else {
                            lang.text("Stop", "Остановить")
                        })
                        .min_size(vec2(210., 46.)),
                    )
                    .clicked()
                {
                    self.cancel.store(true, Ordering::Relaxed);
                }
            } else if ui
                .add_enabled(
                    self.preparing || ready,
                    Button::new(
                        Text::new(if self.preparing {
                            lang.text("Retry setup", "Повторить установку")
                        } else if self.job.mix {
                            lang.text("Save mix", "Сохранить микс")
                        } else if self.job.inputs.len() > 1 {
                            lang.text("Separate tracks", "Разделить треки")
                        } else {
                            lang.text("Separate track", "Разделить трек")
                        })
                        .size(17.)
                        .strong()
                        .color(BG),
                    )
                    .min_size(vec2(210., 46.))
                    .fill(MINT)
                    .corner_radius(9),
                )
                .clicked()
            {
                self.start(ui.ctx().clone());
            }
        });
    }
}

fn caption(ui: &mut Ui, text: &str) {
    ui.label(Text::new(text).size(14.).color(MUTED));
}
fn heading(ui: &mut Ui, text: &str) {
    ui.label(Text::new(text).size(20.).strong());
}
fn panel() -> Frame {
    Frame::new()
        .fill(CARD)
        .inner_margin(18)
        .corner_radius(13)
        .stroke(Stroke::new(1_f32, BORDER))
}

impl App {
    fn draw(&mut self, ctx: &egui::Context) {
        self.update_progress(ctx);
        let busy = self.worker.is_some() && !self.preparing;
        if !busy {
            let files = ctx.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .filter_map(|f| f.path.clone())
                    .collect::<Vec<_>>()
            });
            if !files.is_empty() {
                self.add_files(files);
            }
        }
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(24))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(vec2(38., 40.), egui::Sense::hover());
                        for (i, h) in [5., 10., 15., 7., 12., 8., 4.].into_iter().enumerate() {
                            let c = rect.left_center() + vec2(3. + i as f32 * 5., 0.);
                            ui.painter().line_segment(
                                [c - vec2(0., h), c + vec2(0., h)],
                                Stroke::new(3_f32, MINT),
                            );
                        }
                        ui.label(Text::new("DeFormer").strong().size(27.));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.selectable_value(&mut self.language, Language::Russian, "Русский");
                            ui.selectable_value(&mut self.language, Language::English, "English");
                            ui.separator();
                            caption(ui, "CUDA");
                        });
                    });
                    ui.add_space(11.);
                    ui.add_enabled_ui(!busy, |ui| {
                        self.inputs(ui);
                        ui.add_space(9.);
                        ui.spacing_mut().item_spacing.x = 16.;
                        ui.columns(2, |cols| {
                            for (i, col) in cols.iter_mut().enumerate() {
                                panel().show(col, |ui| {
                                    ui.spacing_mut().item_spacing.x = 10.;
                                    ui.set_min_height(402.);
                                    if i == 0 {
                                        self.settings(ui);
                                    } else {
                                        self.stems(ui);
                                    }
                                });
                            }
                        });
                    });
                    ui.add_space(10.);
                    self.footer(ui);
                });
            });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let previous = self.language;
        self.draw(ctx);
        if self.language != previous
            && let Some(path) = Language::path()
        {
            let _ = self.language.save(&path);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[test]
fn drop_select_mix() {
    check_mix(false)
}

#[test]
#[ignore = "requires CUDA"]
fn drop_select_and_separate() {
    check_mix(true)
}

#[cfg(test)]
fn check_mix(run: bool) {
    let ctx = egui::Context::default();
    let mut app = App::new(&ctx, Language::Russian);
    let dir = tempfile::tempdir().unwrap();
    app.job.out = dir.path().into();
    app.job.ckpt = "tests/fixtures/tiny.pt".into();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            vec2(842., 754.),
        )),
        dropped_files: vec![egui::DroppedFile {
            path: Some("tests/fixtures/mix.wav".into()),
            ..Default::default()
        }],
        ..Default::default()
    };
    if run {
        app.prepare(&ctx);
        wait_until_idle(&mut app, &ctx);
        assert!(!app.preparing && !app.completed, "{}", app.status);
    }
    let mut output = ctx.run(input, |ctx| app.draw(ctx));
    assert_eq!(app.job.inputs.len(), 1);
    // Click the rendered controls just as a user would, without a desktop.
    for label in ["Микс", "Вокал", "English", "Save mix"] {
        if label == "Save mix" {
            assert_eq!(app.language, Language::English);
            assert_eq!(app.job.inputs, [PathBuf::from("tests/fixtures/mix.wav")]);
            assert!(app.job.mix && !app.selected[2]);
            let labels: Vec<_> = output
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) => Some(t.galley.text()),
                    _ => None,
                })
                .collect();
            for (english, russian) in LABELS {
                assert!(labels.contains(&english), "Missing {english}");
                assert!(!labels.contains(&russian));
            }
            assert!(labels.contains(&"Save mix"));
        }
        if !run && label == "Save mix" {
            break;
        }
        let pos = output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == label => {
                    Some(t.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("Missing control {label}"));
        for pressed in [true, false] {
            let input = egui::RawInput {
                events: vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            };
            output = ctx.run(input, |ctx| app.draw(ctx));
        }
    }
    assert!(app.job.mix);
    assert_eq!(app.selected.iter().filter(|v| **v).count(), 11);
    assert!(!app.selected[2]);
    if !run {
        return;
    }
    assert_eq!(app.job.stems.len(), 11);
    assert!(!app.job.stems.iter().any(|s| s == "vocals"));
    wait_until_idle(&mut app, &ctx);
    assert!(app.completed, "{}", app.status);
    assert_eq!(app.language.message(&app.status), "Done. Files saved.");
    assert_eq!(app.fraction, 1.);
    assert!(dir.path().join("mix/mix.wav").is_file());
    assert_eq!(dir.path().join("mix").read_dir().unwrap().count(), 1);
}

#[test]
fn language_preference_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("DeFormer/language");
    assert_eq!(Language::load(&file), None);
    for language in [Language::Russian, Language::English] {
        language.save(&file).unwrap();
        assert_eq!(Language::load(&file), Some(language));
    }
    std::fs::write(&file, "invalid").unwrap();
    assert_eq!(Language::load(&file), None);
}

#[test]
fn switching_language_keeps_progress_and_error_details() {
    let ctx = egui::Context::default();
    let mut app = App::new(&ctx, Language::English);
    let (tx, rx) = mpsc::channel();
    app.worker = Some(rx);
    app.preparing = true;
    tx.send(Event::Progress(Progress {
        message: Message::new("Installing CUDA…", "Установка CUDA…"),
        fraction: 0.25,
    }))
    .unwrap();
    app.update_progress(&ctx);
    assert_eq!(app.language.message(&app.status), "Installing CUDA…");
    app.language = Language::Russian;
    assert_eq!(app.language.message(&app.status), "Установка CUDA…");
    assert_eq!(app.fraction, 0.25);
    let error =
        anyhow::anyhow!("offline").context(Message::new("Setup failed", "Ошибка установки"));
    tx.send(Event::Done(Err(error_message(error)))).unwrap();
    app.update_progress(&ctx);
    assert_eq!(
        app.language.message(&app.status),
        "Ошибка установки: offline"
    );
    app.language = Language::English;
    assert_eq!(app.language.message(&app.status), "Setup failed: offline");
}

#[cfg(test)]
fn wait_until_idle(app: &mut App, ctx: &egui::Context) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1800);
    while app.worker.is_some() {
        assert!(std::time::Instant::now() < deadline, "GUI worker timed out");
        app.update_progress(ctx);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[test]
fn setup_error_can_be_retried_without_an_audio_file() {
    let ctx = egui::Context::default();
    let mut app = App::new(&ctx, Language::Russian);
    let (tx, rx) = mpsc::channel();
    app.worker = Some(rx);
    app.preparing = true;
    tx.send(Event::Done(Err("offline".to_owned().into())))
        .unwrap();
    app.update_progress(&ctx);
    assert!(app.error && app.preparing && app.worker.is_none());
    app.add_files(vec!["music.wav".into()]);
    assert_eq!(app.status.english, "offline");
}

fn main() -> eframe::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900., 754.])
            .with_min_inner_size([842., 550.]),
        ..Default::default()
    };
    eframe::run_native(
        "DeFormer",
        opts,
        Box::new(|cc| {
            let language = Language::path()
                .as_deref()
                .and_then(Language::load)
                .unwrap_or_else(Language::system);
            let mut app = App::new(&cc.egui_ctx, language);
            app.prepare(&cc.egui_ctx);
            Ok(Box::new(app))
        }),
    )
}
