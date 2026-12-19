use clap::Parser;
use deformer::Job;
use std::io::IsTerminal;
use std::sync::atomic::AtomicBool;

fn main() -> anyhow::Result<()> {
    let interactive = std::io::stderr().is_terminal();
    let mut previous = String::new();
    let result = Job::parse().run(&AtomicBool::new(false), |p| {
        if interactive {
            eprint!("\r{:5.1}%   {:<72}", p.fraction * 100., p.message);
        } else if p.message.english != previous {
            eprintln!("{}", p.message);
            previous = p.message.english;
        }
    });
    if interactive {
        eprintln!();
    }
    result
}
