# Security Policy

## Supported Versions

| Version | Supported |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

If you discover a security vulnerability in ORBITGUARD AI, please report it responsibly:

1. **Do not** open a public GitHub issue for security vulnerabilities.
2. Email the maintainers or open a private security advisory with:
   - A description of the vulnerability and its potential impact.
   - Steps to reproduce or a minimal proof-of-concept.
   - Any suggested remediation if known.
3. You can expect an initial acknowledgment within 48 hours and a status update within 7 days.

## Operational & Safety Guarantees

ORBITGUARD AI is an **advisory-only** decision-support system for spacecraft collision avoidance:

- **No Autonomous Maneuver Execution**: The system never commands thrusters or executes orbital maneuvers.
- **No Data Fabrication**: Missing Conjunction Data Message (CDM) fields are never silently fabricated.
- **Out-of-Distribution (OOD) Abstention**: Predictions flagged as OOD trigger human-review warnings rather than silent extrapolation.
- **Local-First Execution**: All dataset processing, model training, and dashboard rendering run locally by default without transmitting orbital data to external services.
