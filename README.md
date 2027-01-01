# Youtab Desktop and Simorgh

This repository contains the Windows and macOS desktop source snapshot, the Gateway and the optional Simorgh Provider. The folders below belong to this single repository.

## Where Simorgh runs

| Component | Source |
|---|---|
| Work composer | [Work workspace](Youtab-Agent-Runtime/apps/desktop/src/app/shell/simorgh-workspace.tsx) |
| Electron request routing | [Simorgh Work](Youtab-Agent-Runtime/apps/desktop/electron/simorgh-work.ts) |
| Local arithmetic and attachments | [Packaged Work Brain entry](Youtab-Agent-Runtime/apps/desktop/electron/work_calculation.py) |
| Deterministic calculations | [Code First](youtab-ai-os/services/gateway/app/youtab_chat/code_first.py) |
| Verification and audit | [Brain runtime](youtab-ai-os/services/gateway/app/brain/runtime.py) |
| Managed inference | [Gateway Simorgh](youtab-ai-os/services/gateway/app/inference/simorgh.py) |
| Optional HTTP and MCP transport | [Simorgh Provider](simorgh-provider/) |

Personal calculations run locally. The optional provider forwards authorized requests to the configured Gateway. It does not issue verification receipts. The provider tests use a controlled backend and do not certify an end-to-end installation.

## Downloads

[Releases](https://github.com/eimanghazaei/youtab-desktop-releases/releases) lists published downloads. Source archives are not installers. Verify the publisher and checksum before installation. Only use a release explicitly approved for your platform.

## Rights and authorized use

Copyright © Youtab B.V. All rights reserved in Youtab B.V. proprietary materials. Public availability grants no general license to install, use, modify, redistribute or resell the software. Use requires separate authorization from Youtab B.V. Applicable law, GitHub platform rights and the respective licenses of third-party components remain unaffected.
