# Security Policy

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities. Report vulnerabilities privately via GitHub Security Advisories or email `support@aldeon.app`.

## Security Design Principles

- **Passwordless Authentication:** Zero password storage; Email OTP codes are salted HMAC-SHA256 hashes with expiration and attempt limits; Apple/Google tokens are verified against JWKS.
- **Local-First Network Isolation:** Binds `127.0.0.1` by default; LAN access (`--lan`) requires paired-device authentication plus user sessions.
- **CORS & Private Network Access:** Explicit origin allowlist with `Access-Control-Allow-Private-Network: true` for loopback browser clients.
- **Secret Hygiene:** Enforced via `.gitignore` deny-lists and `gitleaks` in CI.
