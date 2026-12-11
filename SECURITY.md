# Security Policy

## Supported Branches

Security updates apply to the latest state of the `main` branch and its deployed browser build.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Advisories" -> "Report a vulnerability") on the repository. Include:

- A clear description of the issue and affected component (browser UI, ONNX inference loader, training/export pipeline, or C++ native engine).
- Minimal steps or a proof of concept to reproduce it.
- Any suggested fix or mitigation, if you have one.

We aim to acknowledge reports within 3 business days and coordinate a fix before public disclosure.

## Client-Side Security Architecture

- **Static client execution:** The browser game runs entirely on the player's device with no user accounts, server-side sessions, cookies, or tracking scripts.
- **Model integrity verification:** Before creating an ONNX Runtime Web session, [the ONNX player](src/computer/onnx/onnxPlayer.ts) verifies the SHA-256 checksum of downloaded `.onnx` weights against [the generated registry](public/models/registry.json).
- **Schema and rule enforcement:** Every computer and human move passes legal-action masking (`650` discrete action IDs) and is re-validated by [the rule engine](src/game/rules.ts) before mutating game state.
- **Dependency scanning:** GitHub Actions runs `npm audit --audit-level=high` on every push and pull request, alongside weekly Dependabot security updates for `npm`, `pip`, and GitHub Actions.
