mod domain;
mod infrastructure;
mod application;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    let result = match args[1].as_str() {
        "compress" => application::codec::cmd_compress(&args[2..]),
        "decompress" => application::codec::cmd_decompress(&args[2..]),
        "hybrid-eval" => application::codec::cmd_hybrid_eval(&args[2..]),
        "baseline" => application::codec::cmd_baseline(&args[2..]),
        "cm-eval" => application::codec::cmd_cm_eval(&args[2..]),
        "cm-ablate" => application::ablation::cmd_cm_ablate(&args[2..]),
        "benchmark" => application::benchmark::cmd_benchmark(&args[2..]),
        "mamba-eval" => application::codec::cmd_mamba_eval(&args[2..]),
        "pack" => application::insight::cmd_pack(&args[2..]),
        "unpack" => application::insight::cmd_unpack(&args[2..]),
        "synth" => application::insight::cmd_synth(&args[2..]),
        "similarity" => application::insight::cmd_similarity(&args[2..]),
        "api" => application::api::cmd_api(&args[2..]),
        "--help" | "-h" | "help" => { print_usage(); Ok(()) }
        other => {
            eprintln!("error: unknown command '{}'", other);
            eprintln!();
            print_usage();
            std::process::exit(1);
        }
    };

    if let Err(e) = result {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}

fn print_usage() {
    eprintln!("redukt — Neural compression engine (RWKV-7 + Context Mixing + Arithmetic Coding)");
    eprintln!();
    eprintln!("Commands:");
    eprintln!("  compress    Compress a file to RDKT format");
    eprintln!("  decompress  Decompress an RDKT file to original");
    eprintln!("  hybrid-eval Evaluate BPB with full ensemble (no output file)");
    eprintln!("  baseline    Evaluate BPB with RWKV-only (no ensemble)");
    eprintln!("  benchmark   Evaluate compression vs gzip/brotli/zstd (JSON report)");
    eprintln!("  cm-eval     Spectral analysis of weight matrices");
    eprintln!("  cm-ablate   Code length per CM component and per top-K (Mamba, no output file)");
    eprintln!("  mamba-eval  Evaluate BPB with Mamba SSM backbone (no ensemble)");
    eprintln!("  pack        Compress into independent segments (RDKS) + analytic sidecar files");
    eprintln!("  unpack      Restore an RDKS container: all, a byte / segment range, or token ids");
    eprintln!("  synth       Reproducible synthetic text sampled from the model with a seed");
    eprintln!("  similarity  Code length of a file alone and after each reference file");
    eprintln!("  api         Start HTTP API server");
    eprintln!();
    eprintln!("Usage:");
    eprintln!("  redukt compress    --input <FILE> --output <FILE> [options]");
    eprintln!("  redukt compress    --input-dir <DIR> --output-dir <DIR> --jobs <N> [options]");
    eprintln!("  redukt decompress  --input <FILE> --output <FILE> [--weights <DIR>]");
    eprintln!("  redukt decompress  --input-dir <DIR> --output-dir <DIR> [--jobs <N>]");
    eprintln!("  redukt hybrid-eval --input <FILE> [options] [--log <FILE>]");
    eprintln!("  redukt baseline    --input <FILE> [--weights <DIR>] [--bytes <N>] [--log <FILE>]");
    eprintln!("  redukt benchmark   --input <FILE_OR_DIR> --output <JSON> [options]");
    eprintln!("  redukt cm-eval     --output <FILE> [--weights <DIR>]");
    eprintln!("  redukt cm-ablate   --input <FILE> [--bytes <N>] [--weights <DIR>] [--quant <L>] [--reset-every <N>]");
    eprintln!("  redukt pack        --input <FILE> --output <FILE.rdks> [--segment-bytes <N>] [--split lines|bytes]");
    eprintln!("                     [--emit <LIST>] [--format jsonl|csv] [--bytes <N>] [--jobs <N>]");
    eprintln!("                     (or --input-dir <DIR> --output-dir <DIR>)");
    eprintln!("  redukt unpack      --input <FILE.rdks> --output <FILE> [--segments <A:B> | --range <OFFSET:LENGTH>]");
    eprintln!("                     [--emit bytes|tokens] [--jobs <N>]   |   --input <FILE.rdks> --list");
    eprintln!("  redukt synth       --output <FILE> | --output-dir <DIR> --count <N>  [--seed <S>] [--bytes <N>]");
    eprintln!("                     [--temperature <T>] [--prompt <TEXT> | --prompt-file <FILE>] [--keep-prompt]");
    eprintln!("  redukt similarity  --input <FILE> --reference <FILE>... | --reference-dir <DIR>  [--bytes <N>]");
    eprintln!("                     [--reference-bytes <N>] [--format csv|jsonl]");
    eprintln!("  redukt api         [--bind <ADDR>] [--port <PORT>] [--weights <DIR>] [--backbone <B>] [--quant <L>]");
    eprintln!();
    eprintln!("Options:");
    eprintln!("  --input <FILE>       Input file path");
    eprintln!("  --output <FILE>      Output file path");
    eprintln!("  --weights <DIR>      Weights directory or .gguf file (default: weights/rwkv7-0.1b)");
    eprintln!("  --bytes <N>          Max bytes to process (0 = all)");
    eprintln!("  --lr <F>             Bias head learning rate (default: 0.30)");
    eprintln!("  --ngram-scale <F>    N-gram logit bias scale (default: 0.5)");
    eprintln!("  --mix-eta <F>        Adaptive mixer learning rate (default: 0.01)");
    eprintln!("  --tau <F>            Surprise-modulated lr decay (0 = static, default: 0)");
    eprintln!("  --emb-surgery <M>    Embedding surgery method (analyze|norm|center|spread)");
    eprintln!("  --log <FILE>         Structured .jsonl log output");
    eprintln!("  --quant <LEVEL>      RWKV: f32, q8, q4, auto (default: auto = q8, a fixed choice). The RWKV level");
    eprintln!("                       is not stored in the archive: decompress needs the same --quant unless it");
    eprintln!("                       was the default.");
    eprintln!("                       Mamba: auto|q8 (default: weight-only Q8) or f32; both write RDKT v5.");
    eprintln!("                       f32 gives ~1% better BPB and is the recommended profile for batches of");
    eprintln!("                       >=16 streams (--input-dir), where aggregate throughput is equal; q8 is ~3.3x");
    eprintln!("                       faster for single files (+0.6..1.2% BPB). decompress ignores this flag:");
    eprintln!("                       the profile always comes from the archive header (a conflicting value fails).");
    eprintln!("  --backbone <B>       rwkv, mamba, mambabyte, plugin, auto (default: auto = route by content);");
    eprintln!("                       any other value is an error (also for --quant, --numeric, --e8e9, --shuffle,");
    eprintln!("                       --delta)");
    eprintln!("                       api: also a comma list (e.g. mamba,rwkv) to load several models at start-up");
    eprintln!("  --bind <ADDR>        api: listen address (default: 0.0.0.0; --host is an alias)");
    eprintln!("  --port <PORT>        api: listen port (default: 8080)");
    eprintln!("  --streaming          Decompress: write output progressively (lower memory)");
    eprintln!("  --e8e9 <MODE>        E8E9 x86 preprocessing: auto (default), on, off");
    eprintln!("  --shuffle <MODE>     Byte-plane shuffle: auto (default), on, on:N, off");
    eprintln!("  --delta <MODE>       Delta coding: auto (default), on, on:N, off");
    eprintln!("  --no-governor        Disable hardware governor (battery/RAM monitoring)");
    eprintln!("  --input-dir <DIR>    Batch mode: compress every file / decompress every .rdkt in DIR");
    eprintln!("  --output-dir <DIR>   Batch mode: output directory (required with --input-dir)");
    eprintln!("  --jobs <N>           Batch mode: files advanced in lockstep per step (default: 8).");
    eprintln!("                       Streams share each weight fetch (GEMV->GEMM); output per file is");
    eprintln!("                       byte-identical to single-file mode. Memory ~6 MB per stream (Mamba).");
    eprintln!("                       Worker threads are set by REDUKT_THREADS, not by --jobs.");
    eprintln!("  --coder <64|32>      Compress: range coder of the stream (R-124). 64 = default; 32 = the coder of");
    eprintln!("                       archives written before R-124 (single file only). Decompress reads the header.");
    eprintln!("  --reset-every <N>    Compress (Mamba family): zero the backbone state every N tokens (R-108;");
    eprintln!("                       0 = never, else a power of two 256..1048576; default 4096). Stored in the");
    eprintln!("                       header, so decompress always follows the archive. Mamba-130M degenerates");
    eprintln!("                       beyond ~16K tokens of context; the reset keeps whole-file BPB near 10 KB.");
    eprintln!("  --verbose, -v        Show per-phase timing breakdown");
    eprintln!();
    eprintln!("Analytic by-products (pack / unpack / synth / similarity; they also take --weights, --backbone,");
    eprintln!("--quant, --numeric, --reset-every and --jobs; no RDKT archive byte changes):");
    eprintln!("  --segment-bytes <N>  pack: nominal segment size (default 16384). Every segment is a whole RDKT");
    eprintln!("                       archive, decodable alone; smaller = finer random access, worse ratio.");
    eprintln!("  --split <MODE>       pack: lines (default: a segment ends at a line end) or bytes (fixed size)");
    eprintln!("  --emit <LIST>        pack: comma list of sidecar files next to the container (default");
    eprintln!("                       summary,segments): summary (.summary.json), segments and lines (code length");
    eprintln!("                       per segment / line), tokens (.tokens.npy), bits (.token_bits.npy),");
    eprintln!("                       embeddings (.embeddings.npy, Mamba on CPU), digest (64-bit logit digest),");
    eprintln!("                       all, none. unpack: bytes (default) or tokens (.npy of token ids).");
    eprintln!("  --format <F>         pack: jsonl (default) or csv tables; similarity: csv (default) or jsonl");
    eprintln!("  --segments <A:B>     unpack: segments A..B-1 only;  --range <OFFSET:LENGTH>: those original bytes");
    eprintln!("  --list               unpack: print the container index (no model is loaded)");
    eprintln!("  --seed <S>           synth: seed of the pseudo-random stream (default 1; sample k uses S + k)");
    eprintln!("  --count <N>          synth: number of samples, run in lockstep (needs --output-dir)");
    eprintln!("  --temperature <T>    synth: logits are divided by T before sampling (default 1.0)");
    eprintln!("  --prompt <TEXT>      synth: text every sample starts from (default: one newline);");
    eprintln!("                       --prompt-file <FILE> reads it; --keep-prompt leaves it in the output");
    eprintln!("  --reference <FILE>   similarity: repeatable; the last --reference-bytes (default 8192) of each");
    eprintln!("                       are read before the first --bytes (default 4096) of the input");
    eprintln!();
    eprintln!("Environment:");
    eprintln!("  REDUKT_THREADS=N     Mamba GEMV/SSM worker threads incl. caller (default: all logical CPUs)");
    eprintln!("  REDUKT_SPIN_US=N     Worker spin before parking, microseconds (default: 100)");
    eprintln!("  REDUKT_NO_SIMD=1     Force scalar kernels (slower; same bytes as the AVX2 kernels since R-104 F2)");
}
