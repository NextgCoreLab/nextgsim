# nextgsim Node/Infrastructure Crates -- 6G Gap Analysis

> Generated: 2026-02-07 | Scope: nextgsim-gnb, nextgsim-ue, nextgsim-cli, nextgsim-common, nextgsim-crypto
>
> **Status before 0.2.0: this is a dated snapshot and many of its gap rows are
> closed.** Checked against `main`: inter-gNB handover is implemented over N2 (no
> Xn-C between gNBs, #341) and re-keys (#150); the gNB sends UE Context Release Request (#245); RRC Setup,
> Release, Resume, Reestablishment, the handover command and the measurement
> report are real UPER (#107, #146); the six gNB 6G tasks and the UE 6G tasks
> run when built with their features and enabled in config; `nextgsim-crypto`
> has NEA1 (`nea.rs`) and ECIES Profile B (`generate_suci_profile_b`) and
> normalises KDF strings with NFKC. File counts, line counts and the source
> line numbers below are from February and no longer match. For the current
> state read the mdBook chapters `architecture/gnb.md` and `architecture/ue.md`
> and `CHANGELOG.md`.

---

## Executive Summary

The five node/infrastructure crates provide a solid 5G NR simulation baseline with fully implemented core protocol stacks (NGAP, RRC, NAS, GTP-U, RLS, SCTP). However, the node-level 6G AI-native functions (SHE/NWDAF/NKEF/ISAC/Agent/FL) are wired only as `TaskId` variants, message enums, and mpsc channel handles on `GnbTaskBase`/`UeTaskBase` -- no consumer `run()` loops are spawned (the actual algorithms live in the separate `nextgsim-isac`/`-fl`/`-she`/`-semantic`/`-nwdaf` crates). RRC Setup, Setup Complete, Setup Request, and Release now use real ASN.1 UPER via the `nextgsim-rrc` codec; only the Measurement Report path still uses a simplified byte format, and several secondary NGAP procedures remain incomplete.

| Crate | 6G Readiness |
|---|---|
| nextgsim-gnb | **5% -- stubs only** |
| nextgsim-ue | **5% -- stubs only** |
| nextgsim-cli | N/A |
| nextgsim-common | N/A |
| nextgsim-crypto | **PQC primitives present (ACVP-validated, `pqc` feature); no procedure uses them** |

---

## 1. nextgsim-gnb

**Binary:** `nr-gnb` | **Dependencies:** nextgsim-common, crypto, ngap, rrc, rls, gtp, sctp

### Implemented (5G baseline)

| Component | File(s) | Key Types/Functions | Status |
|---|---|---|---|
| Task framework | `src/tasks.rs` | `TaskId`, `GnbTaskBase`, `TaskManager`, typed mpsc channels | Fully implemented for 6 core tasks |
| NGAP task | `src/ngap/task.rs` | `NgapTask::run()`, NG Setup, NAS routing, PDU session management | Mostly implemented |
| NGAP AMF context | `src/ngap/amf_context.rs` | `AmfContext`, stream allocation, PLMN matching | Fully implemented |
| RRC task | `src/rrc/task.rs` | `RrcTask`, UL/DL message routing, NAS extraction | Fully implemented |
| RRC UE context | `src/rrc/ue_context.rs` | `RrcUeContext`, `RrcUeContextManager`, C-RNTI allocation | Fully implemented |
| RRC connection | `src/rrc/connection.rs` | `RrcConnectionManager`, Setup/Release/Reconfiguration | Implemented (simplified encoding) |
| RRC handover | `src/rrc/handover.rs` | `GnbHandoverManager`, intra-gNB handover | Partial -- intra-gNB only |
| GTP-U task | `src/gtp/task.rs` | `GtpTask`, tunnel management, loopback mode | Fully implemented |
| GTP-U tunnel | `src/gtp/tunnel.rs` | `GtpTunnel`, `GtpTunnelManager`, TEID allocation | Fully implemented |
| RLS task | `src/rls/task.rs` | `RlsTask`, heartbeat, UE registration, RRC/data transport | Fully implemented |
| SCTP transport | `src/sctp/task.rs` | `SctpTask`, association lifecycle | Fully implemented |
| SCTP AMF conn | `src/sctp/amf_connection.rs` | `AmfConnection`, stream management | Fully implemented |
| CLI server | `src/app/task.rs` | `AppTask`, command routing | Fully implemented |
| CLI handler | `src/app/cli_handler.rs` | `CliHandler`, info/status/ue-list/amf-list | Fully implemented |
| Config loader | `src/app/config_loader.rs` | Config validation, AMF config | Fully implemented |
| Status reporting | `src/app/status.rs` | `GnbStatusInfo`, YAML/JSON | Fully implemented |

### Gaps and Incomplete Items

| Gap | Location | Details |
|---|---|---|
| **6G task stubs (SHE, NWDAF, NKEF, ISAC, Agent, FL)** | `src/tasks.rs:62-67` | `TaskId` enum defines 5 AI-native IDs (the FL aggregator was removed in nextgsim#480). Message types (`SheMessage`, `NwdafMessage`, `NkefMessage`, `IsacMessage`, `AgentMessage`) are defined with detailed fields but **no task implementations exist**. `GnbTaskBase` now also carries channel handles (`she_tx`/`nwdaf_tx`/`nkef_tx`/`isac_tx`/`agent_tx`) and their receivers for the 6G tasks, but no consumer `run()` loops are spawned. |
| UE Context Release Request | `src/ngap/task.rs:752-755` | Comment: "encoding not yet implemented" -- local cleanup only, no NGAP message sent |
| Unhandled NGAP messages | `src/ngap/task.rs` | Several NGAP message types have `_ => { tracing::warn!("not yet handled") }` match arms |
| Inter-gNB handover | `src/rrc/handover.rs:48` | `InterGnb` variant exists in `HandoverType` but comment: "not implemented yet" |
| Simplified RRC encoding | `src/rrc/connection.rs:243-267` | `build_rrc_setup()` and `build_rrc_release()` use simplified byte format, not real ASN.1 PER |
| Simplified handover PDU | `src/rrc/handover.rs:367-396` | `build_handover_rrc_reconfiguration()` and `parse_measurement_report()` use simplified byte format |
| Placeholder task routing | `src/tasks.rs:1223` | 6G message routes use `TaskId::App` as placeholder |

### todo!/unimplemented!/TODO Count

**0** `todo!()` or `unimplemented!()` macros found. Gaps are marked with comments like "not yet implemented" and "simplified".

---

## 2. nextgsim-ue

**Binary:** `nr-ue` | **Dependencies:** nextgsim-common, crypto, nas, rrc, rls, gtp

### Implemented (5G baseline)

| Component | File(s) | Key Types/Functions | Status |
|---|---|---|---|
| Task framework | `src/tasks.rs` | `TaskId` (9 variants), `UeTaskBase`, `TaskManager` | Core tasks implemented; 6G stubs only |
| NAS MM state machine | `src/nas/mm/state.rs` | `MmStateMachine`, `RmState`, `CmState`, `MmState`, `MmSubState`, `UpdateStatus` | Fully implemented per TS 24.501 |
| NAS deregistration | `src/nas/mm/orchestrator.rs`, `src/nas/mm/deregistration.rs` | UE-initiated procedure and collision handling in `MmOrchestrator`; `DeregistrationProcedure` maps a network-initiated request | Fully implemented per TS 24.501 5.5.2 |
| NAS SM procedures | `src/nas/sm/procedure.rs` | `ProcedureTransactionManager`, PTI 1-254, timer management | Fully implemented |
| NAS timer management | `src/timer.rs` | `NasTimerManager`, T3247, T3346-T3582, GPRS Timer 2/3 support | Fully implemented |
| RRC state machine | `src/rrc/state.rs` | `RrcStateMachine`, Idle/Connected/Inactive, transition validation | Fully implemented |
| RRC task | `src/rrc/task.rs` | `RrcTask`, cell selection, measurement, handover, RRC setup/release | Implemented (simplified encoding) |
| RRC cell selection | `src/rrc/cell_selection.rs` | `CellSelector`, suitable/acceptable categories, MIB/SIB1 | Fully implemented per TS 38.304 |
| RRC measurement | `src/rrc/measurement.rs` | `MeasurementManager`, A1-A5 events, SS-RSRP/RSRQ/SINR | Fully implemented |
| RRC handover | `src/rrc/handover.rs` | `HandoverManager`, T304 timer, state machine | Fully implemented (simplified PDU parsing) |
| RLS task | `src/rls/task.rs` | `RlsTask`, UeCellSearch, heartbeat-based cell discovery | Fully implemented |
| TUN task | `src/tun/task.rs` | `TunTask`, TUN interface lifecycle, IP packet handling | Fully implemented |
| TUN interface | `src/tun/interface.rs` | `TunInterface`, async via tun-rs | Fully implemented |
| App task | `src/app/task.rs` | `AppTask`, CLI server, status, NAS action execution | Fully implemented |
| CLI handler | `src/app/cli_handler.rs` | Command handling: info, status, timers, deregister, ps-establish, ps-release | Fully implemented |
| Config loader | `src/app/config_loader.rs` | HPLMN, gNB search list, subscriber key, protection scheme validation | Fully implemented |
| Status reporting | `src/app/status.rs` | `UeStatusInfo`, `StatusReporter`, YAML/JSON | Fully implemented |

### Gaps and Incomplete Items

| Gap | Location | Details |
|---|---|---|
| **6G task stubs (SheClient, NwdafReporter, IsacSensor, FlParticipant, SemanticCodec)** | `src/tasks.rs:72-76` | 5 AI-native `TaskId` variants defined. Message types (`SheClientMessage`, `NwdafReporterMessage`, `IsacSensorMessage`, `FlParticipantMessage`, `SemanticCodecMessage`) have detailed fields (inference requests, sensing, FL training, semantic encode/decode) but **no task implementations**. `UeTaskBase` only has handles for 4 core tasks. |
| 6G message routing | `src/tasks.rs:1441` | Uses `TaskId::App` as placeholder for 6G message routing |
| ps-release-all incomplete | `src/app/cli_handler.rs:523-524` | Only releases first PDU session; comment: "In a full implementation, this would queue releases for all sessions" |
| Simplified Measurement Report only | `src/rrc/task.rs` (`send_measurement_report`) | RRC Setup Complete and RRC Setup Request now use real UPER (`encode_rrc_setup_complete`/`encode_rrc_setup_request` from `nextgsim-rrc`); only the Measurement Report path still builds a simplified byte format. |
| Simplified handover PDU | `src/rrc/handover.rs:255-304` | `parse_handover_command()` and `build_reconfiguration_complete()` use simplified format |
| UAC always allows | `src/rrc/task.rs` | UAC (Unified Access Control) check always returns `true` |
| Cell selection heuristic | `src/main.rs:780` | "Select the cell with best signal (or just the first one for now)" |

### todo!/unimplemented!/TODO Count

**0** `todo!()` or `unimplemented!()` macros found. Gaps marked with comments.

---

## 3. nextgsim-cli

**Binary:** `nr-cli` | **Dependencies:** nextgsim-common, clap, tokio

### Implemented

| Component | File | Key Types/Functions | Status |
|---|---|---|---|
| CLI entry point | `src/main.rs` | clap CLI, interactive mode, dump nodes, execute commands | Fully implemented |
| CLI client | `src/client.rs` | `CliClient`, UDP send_command, receive_message with timeout | Fully implemented |
| Protocol codec | `src/protocol.rs` | 5 `MessageType` variants, encode/decode with version header | Fully implemented |
| Process table | `src/proc_table.rs` | `/tmp/nextgsim.proc-table/` discovery, `ProcTableEntry` | Fully implemented |

### Gaps

| Gap | Details |
|---|---|
| No 6G-specific commands | CLI only supports 5G node commands; no hooks for NWDAF analytics, SHE offload, ISAC sensing, FL training, or semantic codec control |

### Completeness: **95%** (fully functional for current feature set)

---

## 4. nextgsim-common

**Dependencies:** serde, thiserror, bytes, bitflags, tracing, tokio

### Implemented

| Component | File | Key Types | Status |
|---|---|---|---|
| BitBuffer | `src/bit_buffer.rs` | `BitBuffer`, `BitBufferReader`, bit-level read/write | Fully implemented with tests |
| BitString | `src/bit_string.rs` | `BitString`, variable-length bit sequences | Fully implemented with tests |
| CLI server | `src/cli_server.rs` | `CliServer`, `CliMessage`, `ProcTableEntry`, UDP command server | Fully implemented with tests |
| Config | `src/config.rs` | `GnbConfig`, `UeConfig`, `AmfConfig` | Fully implemented |
| Error types | `src/error.rs` | `Error` enum (Config, Protocol, Network, ASN.1, Crypto, State, YAML) | Fully implemented |
| Logging | `src/logging.rs` | `init_logging()`, protocol message logging, hex dump | Fully implemented with tests |
| OctetString | `src/octet_string.rs` | `OctetString`, append/get multi-byte, hex, XOR | Fully implemented with tests |
| OctetView | `src/octet_view.rs` | `OctetView`, sequential byte parsing | Fully implemented with tests |
| Transport | `src/transport.rs` | `UdpTransport`, async bind/send/recv | Fully implemented with tests |
| Types | `src/types.rs` | `Plmn`, `Tai`, `SNssai`, `Supi`, core 5G types | Fully implemented |

### Gaps

| Gap | Details |
|---|---|
| No 6G-specific types | Missing types for: ISAC sensing data, semantic communication metadata, FL model parameters, SHE compute descriptors |
| PQC config selects algorithms nothing reads | `PqcConfig` exists in `src/config.rs` (deserialised from the `pqc:` key) with `KemAlgorithm` and `SignAlgorithm` enums restricted to the parameter sets `nextgsim-crypto` actually implements. No node crate consumes it, because no 3GPP procedure specifies where a PQC key exchange or signature belongs -- so the config describes an intent, not a behaviour. |

### Completeness: **95%** (fully functional for 5G; no 6G extensions)

---

## 5. nextgsim-crypto

**Dependencies:** nextgsim-common, aes, ctr, cmac, sha2, hmac, x25519-dalek, rand, zuc

### Implemented

| Component | File | Key Functions | Status |
|---|---|---|---|
| AES-128 | `src/aes.rs` | `Aes128Block`, `Aes128Cmac`, `xor_block` | Fully implemented, RFC 4493 test vectors |
| ECIES Profile A | `src/ecies.rs` | `ecies_encrypt/decrypt`, `generate_suci_profile_a`, X25519 + AES-CTR + HMAC-SHA256 | Fully implemented per TS 33.501 |
| KDF | `src/kdf.rs` | `derive_kausf/kseaf/kamf/knas_enc/knas_int/kgnb/nh/res_star`, HMAC-SHA256 | Fully implemented per TS 33.501 Annex A |
| Milenage | `src/milenage.rs` | `Milenage` f1-f5, f1\*/f5\*, `compute_opc` | Fully implemented, 6 3GPP TS 35.207 test sets |
| NEA2 | `src/nea.rs` | `nea2_encrypt/decrypt`, AES-128-CTR | Fully implemented, 3GPP test vector |
| NIA1/NIA2/NIA3 | `src/nia.rs` | `nia1_compute_mac` (SNOW3G), `nia2_compute_mac` (AES-CMAC), `nia3_compute_mac` (ZUC) | Fully implemented, 3GPP test vectors |
| SNOW3G | `src/snow3g.rs` | `Snow3g`, `uea2_f8`, `uia2_f9` | Fully implemented, 3GPP TS 35.222 test vectors |
| ZUC (NEA3) | `src/zuc.rs` | `nea3_encrypt/decrypt` | Fully implemented, 3GPP TS 35.222 test vectors |

### Gaps

| Gap | Details |
|---|---|
| **PQC primitives exist; no procedure uses them** | ML-KEM (FIPS 203, `src/pqc_kem.rs`), ML-DSA (FIPS 204, `src/pqc_sign.rs`) and a hybrid X25519+ML-KEM-768 KEM (`src/hybrid.rs`) are implemented at all parameter sets and validated against NIST ACVP known-answer vectors, behind the off-by-default `pqc` feature. The remaining gap is INTEGRATION, and it is not ours to close unilaterally: 3GPP has frozen no normative PQC specification (SA3 migration is study-phase, TR 33.871), so there is no standardised procedure to wire them into. Nothing outside `nextgsim-crypto` calls them. |
| No NEA1 (SNOW3G ciphering) | Only `nea2_encrypt` and `nea3_encrypt` exposed; NEA1 ciphering wrapper not provided (though `uea2_f8` exists in snow3g.rs) |
| No ECIES Profile B | Only Profile A (X25519) implemented; Profile B (secp256r1) not implemented |
| NFKC normalization missing | `encode_kdf_string()` in `src/kdf.rs:358` notes: "Full NFKC normalization is not implemented" |
| No 256-bit security | All algorithms are 128-bit; 6G may require 256-bit variants (ZUC-256, SNOW5G) |

### Completeness: **90%** for 5G | PQC primitives ACVP-validated, procedure integration blocked on 3GPP

---

## Cross-Crate 6G Gap Summary

### Defined but Unimplemented 6G Functions

| Function | gNB TaskId | UE TaskId | Message Types Defined | Implementation |
|---|---|---|---|---|
| **SHE** (Sub-network Heterogeneous Edge) | `She` | `SheClient` | Inference request/response, edge node update, offload computation | None |
| **NWDAF** (Network Data Analytics) | `Nwdaf` | `NwdafReporter` | Report measurement, trajectory prediction, handover recommendation | None |
| **NKEF** (Network Key Escrow Function) | `Nkef` | -- | Key request/response, key rotation | None |
| **ISAC** (Integrated Sensing and Communication) | `Isac` | `IsacSensor` | Start/stop sensing, sensing measurement, fused position request | None |
| **Agent Framework** | `Agent` | -- | Agent coordination messages | None |
| **Federated Learning** | -- (removed in nextgsim#480; the server is the `nr-fl-server` AF on N6) | `FlParticipant` | Global model receive, training start, sample add, update submit | None |
| **Semantic Communication** | -- | `SemanticCodec` | Encode/decode, encoder/decoder update, adaptive compression | None |

### Architecture Readiness for 6G

The task framework (`TaskManager`, typed mpsc channels, `TaskId` enum) is **well-designed for extension**:
- Adding a 6G task requires: (1) implementing the task struct with `run()`, (2) adding a channel handle to `GnbTaskBase`/`UeTaskBase`, (3) spawning in `TaskManager`
- Message types are already defined with rich field structures
- The gap is pure implementation, not architectural

### Missing Infrastructure for 6G

1. **Post-quantum cryptography** -- The PRIMITIVES are in nextgsim-crypto (ML-KEM, ML-DSA, hybrid X25519+ML-KEM-768, behind the `pqc` feature, ACVP-validated). What is missing is a procedure that uses them, which waits on 3GPP: SA3's PQC migration is study-phase (TR 33.871), so no stage-3 specification defines where a PQC key exchange or signature belongs in a 5G/6G procedure.
2. **AI/ML runtime integration** -- No model loading/inference in node crates (exists in nextgsim-ai but not wired in)
3. **Real ASN.1 encoding** -- RRC messages use simplified byte formats; needed for standards compliance
4. **Inter-gNB handover** -- Only intra-gNB handover implemented
5. **Full NGAP procedure set** -- Several message types unhandled
6. **6G CLI commands** -- No CLI hooks for AI-native functions
7. **6G config types** -- No configuration structs for ISAC, SHE, FL, semantic codec parameters
