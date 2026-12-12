# Security policy

## Supported versions

Assay is pre-1.0. Security fixes go into the latest release and the default branch only.

## Reporting a vulnerability

Please do not put exploit details in a public issue. Open an issue that says only that you have a security report
and asks for a private contact channel, and the maintainer will reply with one. Include the version or commit, your
platform, steps to reproduce and the impact you expect once a private channel is set up. The maintainer aims to
acknowledge reports within a week.

## Threat model

Assay is a local tool. It runs on one user's machine, in that user's account, on models that user chose. It has no
accounts. The library and the analysis commands open no network listener. The one exception is `assay serve` (alias
`assay ui`), which listens on the loopback interface only: see
[The local workbench](#the-local-workbench-assay-serve).

**What is untrusted.** Model sources (`--model`, `--target`, `--tokenizer`, `--adapter`, and `--sae` strings), model
repositories, LoRA adapters, Sparse Autoencoder weights/configs, and local checkpoint folders: weights, configs,
tokenizers, chat templates and any Python code they ship. Text and JSON files passed with `--text`, `--prompt`,
`--prompts-file`, `--prompts-json`, `--pos-file`, `--neg-file` and `--roles-json`. Recipe, pre-registration, and saved
result JSON files. For the workbench, also every HTTP request, inline prompt list, and saved result file opened,
compared, or exported through the page.

**Defaults that protect you:**

- **No checkpoint code.** `trust_remote_code` is False unless you pass `--trust-remote-code` (CLI) or
  `trust_remote_code=True` (`load_model`). Only enable it for repositories whose code you have read.
- **Safetensors only, by default.** Pickled `.bin` / `.pt` weights are refused, because loading a pickle can execute
  code. A local folder holding only pickled weights is rejected before anything is opened. `--allow-pickle`
  (`allow_pickle=True`) lifts this for checkpoints you trust; `use_safetensors=False` requires it.
  `--safetensors-only` is still accepted and is now the default.
- **Source allowlist.** A model, tokenizer or adapter source must be an existing local directory, a Hub id
  (`owner/repo`) or `https://huggingface.co/<owner>/<repo>[/tree/<revision>]`. Other URL schemes and hosts, UNC network
  paths (`\\server\share` / `//server/share`), credentials, ports, query strings, fragments, control characters and
  `..` segments in URLs, Hub ids and revisions are refused, so a source string cannot point Assay at an arbitrary
  server. Local paths resolve through the OS filesystem and must name an existing directory. A revision in the URL that
  conflicts with `--revision` is an error.
- **Preflight of local folders.** Before Transformers or safetensors touch a local folder, `config.json`,
  `adapter_config.json`, `tokenizer_config.json` and `generation_config.json` must be regular files of at most 2 MiB,
  and every `*.safetensors` file's 8-byte header length must be between 1 byte and 100 MiB and fit inside the file.
  A forged header (for example a length of 2^62) fails with exit code 1 without allocating memory.
- **No silent truncation.** Weights that do not cover every layer the config declares are refused (Assay never runs
  on silently random-initialised layers), and so is a checkpoint holding weights for decoder layers the config does
  *not* declare, which Transformers would otherwise drop without a word. Pass `max_layer` to truncate on purpose.
  Weight-only folders that would yield an empty tokenizer are refused too.
- **LoRA adapters are merged in pure safetensors.** Only `adapter_config.json` (plain JSON, at most 2 MiB) and
  `adapter_model.safetensors` are read, and a remote adapter downloads only those two files. Pickled adapter files are
  never loaded, whatever `--allow-pickle` says. Every tensor must be a `lora_A` / `lora_B` pair or a declared
  `modules_to_save` weight: unknown tensors, orphan halves, NaN or Inf values, missing target modules, wrong shapes or
  ranks, `auto_mapping` without `--trust-remote-code`, and unsupported variants (DoRA, Megatron, LoRA bias, ...) are
  refused. All checks run before any weight changes, so a refused adapter leaves the model untouched.
- **Chat-template guard.** Before a tokenizer's `chat_template` is rendered (`--chat-template` in `audit`, `phase`
  and `steer`), templates over 32,768 characters, or containing common Python-introspection and Jinja2 escape constructs
  (`__class__`, `__globals__`, `__subclasses__`, `cycler`, `joiner`, `lipsum`, `|attr`, escaped underscores, `os.popen`,
  `subprocess`, `eval(`, ...), are refused. This blocklist is defense-in-depth on top of Transformers'
  `ImmutableSandboxedEnvironment`; it is not exhaustive against obfuscated Jinja2 syntax and does not bound render
  time on hostile loops, so only pass `--chat-template` for tokenizers you trust.
- **Sparse Autoencoders (`load_sae`, `assay features --sae`) are pure safetensors.** SAE weights are read only from
  `.safetensors` files (pickled `.bin`, `.pt`, `.pth`, `.ckpt`, and `.pkl` files are unconditionally refused). Local
  and remote SAE sources pass the exact same source allowlist (`normalize_model_source`), 2 MiB JSON limit on
  `cfg.json` / `config.json`, 100 MiB safetensors header preflight, strict finite-value tensor checks, and SHA-256
  integrity hashing.
- **Input files and cache deletion are bounded.** `--pos-file`, `--neg-file`, `--roles-json`, `--prompts-file`, and
  `--prompts-json` must be regular files of at most 2 MiB, checked before reading (directories and FIFOs are refused,
  exit code 2).
  Pre-registration files require a valid lowercase 64-hex `spec_sha256` on load and reject unknown or mismatched
  derived fields (`PreregSpec`; tamper-evident when `spec_sha256` is recorded externally). `assay cache clear` requires
  explicit `--yes`, preflights every known cache subdirectory (`resid_norms`, `corpus`) atomically before deletion,
  and refuses symlinks, Windows junctions, filesystem roots, and `$HOME`. Markdown reports collapse newlines and
  neutralize raw HTML tag openers (`<`), Markdown link/image brackets (`[` and `]`), and leading block/list markers in
  interpolated payload fields, titles, warnings, and caveats; standalone HTML reports (`assay report --format html` and
  `/api/report`) escape every data string via `html.escape(..., quote=True)`, include a strict
  `Content-Security-Policy` `<meta>` tag, and emit zero `<script>` tags and zero external URLs.
- **No telemetry.** Assay sends nothing anywhere. It uses the network only when Hugging Face libraries download a
  model or tokenizer you named, or when you call `Corpus.fineweb`. Set `HF_HUB_OFFLINE=1` to forbid even that. The
  test suite runs with it set.

## The local workbench (`assay serve`)

**It is not a boundary between users of one machine.** Any process that can open a connection to the loopback port,
including one running under another account, can read the token from `/api/session`, start jobs, read results and keep
the server busy. Do not run it on a shared machine, and do not expose the port through a proxy, a tunnel, port
forwarding or a published container port. It speaks plain HTTP and has no login.

What it does defend against is web pages and other hosts:

- **Loopback only.** `--host` must be `127.0.0.1`, `::1` or `localhost` (which binds `127.0.0.1`). Anything else is
  refused (exit code 2, `ValueError` in Python).
- **DNS rebinding.** Every request needs a `Host` header naming the loopback address and port, or it gets 403.
- **Cross-site requests.** API requests from another `Origin`, or marked cross-site by `Sec-Fetch-Site`, get 403.
  Every `POST` needs a random per-process token in `X-Assay-Token`. No CORS header is ever sent.
- **Headers.** Every response carries `Content-Security-Policy` (`default-src 'self'`, no inline script or style),
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` and same-origin
  resource and opener policies. API responses are `Cache-Control: no-store`.
- **Requests cannot loosen the defaults or read arbitrary files.** Unknown parameters are refused. `trust_remote_code`
  and `allow_pickle` come only from the flags the server was started with, and requests cannot set the device, an
  output path or any input file path (`--pos-file`, `--neg-file`, `--roles-json`, `--prompts-json`, `--sae`, `--out`).
  Recipes on `audit`, `phase_curve`, and `trajectory` are parsed from request text and never read from disk;
  contrastive prompts for `decompose`, `scan`, `erase`, and `features` are passed inline (`pos_texts`, `neg_texts`),
  and `features` over HTTP accepts only the boolean `use_tiny_sae` (never a local SAE disk path). Model, target
  (`transplant` and `geometry --mode align`), and adapter sources pass the same allowlist and folder preflight as on
  the command line. As on the command line, a source may name any checkpoint folder the account can read, or a Hub
  repository to download.
- **Health, comparison, and report endpoints.**
  - `GET /api/health` returns loopback status (`ok`, `version`, `uptime_seconds`, `queued`, `running`) under `Host`,
    `Origin`/`Sec-Fetch-Site`, `Cache-Control: no-store`, and all `SECURITY_HEADERS`. It never exposes `X-Assay-Token`.
  - `POST /api/compare` compares two runs given strictly as 16-hex job IDs or inline JSON objects (strict RFC 8259
    JSON, 16 MiB cap, requires `Host`, `Origin`, and `X-Assay-Token`). Any string that is not a 16-hex job ID is
    rejected with HTTP 400 and never passed to the filesystem.
  - `POST /api/report` renders Markdown (`md`) or standalone HTML (`html`) from a 16-hex `job_id` or inline `data` JSON
    object (strict RFC 8259 JSON, 16 MiB cap, requires `Host`, `Origin`, and `X-Assay-Token`), never reading disk paths,
    and returns strictly escaped output inside a JSON envelope with `SECURITY_HEADERS`.
- **Bounds.** Request bodies are capped (2 MiB for `/api/run`, 16 MiB for `/api/inspect-json`, `/api/compare`, and
  `/api/report`), lists at 256 entries, and one job runs at a time with at most four waiting. A job has no time limit;
  cancel it from the page.
- **Errors and files.** Errors are one-line JSON without tracebacks, with Hugging Face tokens redacted. Static files
  are served only from the package's `static` folder. The server writes no files of its own; jobs use the same caches as
  the command line. Files dropped on the page are read by the browser (one with bare `NaN` literals is also sent to the
  local server). `--preload` files are visible to anyone who can reach the server.

**Out of scope:**

- the behaviour of the models themselves;
- other users or processes on the same machine reaching the workbench port (see above);
- vulnerabilities in PyTorch, Transformers or other dependencies (report those upstream);
- setups where the user deliberately enabled `--trust-remote-code` or `--allow-pickle` for an untrusted source;
- remote safetensors files: their headers are checked by the safetensors library itself after download (the local
  preflight covers folders on disk and downloaded adapters).

## Scope

In scope: code execution, file writes outside `--out` and the cache directories, or network access caused by Assay
itself when it loads a model, a checkpoint folder, a recipe or a text file. For the workbench, also anything a web page
or another host can make it do, and script injection through model output or a result file.
