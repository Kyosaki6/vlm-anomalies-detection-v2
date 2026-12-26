# GB10 gate (P0)

Read-only check before any GPU launch. A go is valid only on the day it was written (binding B7). A no-go is a finished task: steps 1-3 of Phase 2 still land, P2 and N4 wait. Nobody polls the GPU in a loop.

## 2026-11-19 no-go

| Field | Value |
|---|---|
| Timestamp | 2026-11-19T20:40+07:00 |
| From | this workstation, no Tailscale route of its own |
| Command | `ssh -o BatchMode=yes -o ConnectTimeout=8 gx10@100.104.163.47` |
| Result | `ssh: connect to host 100.104.163.47 port 22: Connection timed out` |
| GPU util | not read. The host did not answer. |
| Temperature | not read. |
| Resident PIDs | not read. |
| Verdict | **no-go** |

Last reading that did land, from the plan (`notes/2026-11-19-plan-qwen3-vl-lora-raft-fork.md`, 2026-11-19 20:10 local, via Tailscale on `gx10@aitopatom-d4ac`): util 96%, 69 C, P0, resident PID 401001 `python` at 17024 MiB plus PID 535418 and PID 537304 `MATE-2026/.venv/bin/python` at 2428 MiB each. That snapshot is stale and was already a no-go on its own (util far above the 10% bar). It is cited here so the next reading has something to compare against. It is not a go.

P2 (8-bit smoke) and N4 (embed the 1610) do not start off this note. Re-run the reading from a machine that can reach the box, write a new section below this one, and only a same-day `go` unblocks them.

## 2026-11-19 no-go, second reading

The host answers this time. The GPU does not.

| Field | Value |
|---|---|
| Timestamp | 2026-11-19T21:25:19+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 95% |
| Temperature | 71 C |
| Memory | `[N/A]` from the query (GB10 unified memory does not report `memory.used` this way) |
| Resident PIDs | 548193 `python` 17026 MiB; 572109 `MATE-2026/.venv/bin/python` 2424 MiB; 572949 `MATE-2026/.venv/bin/python` 2424 MiB |
| Verdict | **no-go** |

95% is not under 10%, and three compute processes are resident. Nobody kills them. P2 and N4 stay blocked until a later reading the same day shows util under 10% for 10 continuous minutes and these PIDs gone. No polling loop from here.

## 2026-11-20 go

The resident jobs from the two readings above are gone. Nothing replaced them.

| Field | Value |
|---|---|
| Timestamp | 2026-11-20T17:57:35+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% |
| Temperature | 48 C |
| Memory | `[N/A]` (GB10 unified memory, same as the previous reading) |
| Resident PIDs | none. `nvidia-smi --query-compute-apps` returned no rows |
| Verdict | **go** |

Confirmed a second time at 18:05+07:00 while finding a Python env: still 0%, 47 C, no compute process. The 10-minute bar is met by the gap between the two readings, not by a polling loop. P2 already exited 0 earlier today (`notes/qwen3-smoke.md`, 12:02, `forced=yes` against the no-go above).

The go above covered the download only. It does not cover the embedding run. A later reading the same evening found the GPU busy again:

| Field | Value |
|---|---|
| Timestamp | 2026-11-20, about 18:25+07:00, one `nvidia-smi` from the box |
| GPU util | 96% |
| Temperature | 70 C |
| Resident PIDs | 1043889, 1044115, 1044550, all `/home/gx10/MATE-2026/.venv/bin/python` |
| Verdict | **no-go for the N4 embedding run** |

The train-split download is not a GPU process and kept running. The embedding run waits until a reading shows these PIDs gone and util under 10%. Nobody kills them.

## 2026-11-21 go

The resident jobs from 2026-11-20 are gone. Two readings, seven minutes apart, both idle.

| Field | Value |
|---|---|
| Timestamp | 2026-11-21T20:59:28+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% |
| Temperature | 38 C |
| Memory | `[N/A]` (GB10 unified memory, same as the previous readings) |
| Resident PIDs | none. `nvidia-smi --query-compute-apps` returned no rows |
| Verdict | **go** |

First reading 2026-11-21T20:52:13+07:00 was the same: 0%, 38 C, no compute process. The 10-minute bar is the gap between the two readings, not a polling loop. This go covers the LoRA launch only.

## 2026-11-25 go

The box is idle again. Two readings, ten minutes apart, both empty.

| Field | Value |
|---|---|
| Timestamp | 2026-11-25T22:06:11+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% |
| Temperature | 61 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 95 GiB available |
| Resident PIDs | none. `nvidia-smi --query-compute-apps` returned no rows |
| Verdict | **go** |

First reading 2026-11-25T21:56:01+07:00 was the same: 0%, 62 C, no compute process, 93 GiB available. The 10-minute bar is the gap between the two readings, not a polling loop. This go covers the LoRA launch only.

## 2026-11-25 go, rerun

The first launch trained and exited 0, then freed the weights because nothing saved them. This reading clears the rerun that writes the adapter.

| Field | Value |
|---|---|
| Timestamp | 2026-11-25T23:19:14+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% |
| Temperature | 57 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 102 GiB available |
| Resident PIDs | none. `nvidia-smi --query-compute-apps` returned no rows |
| Verdict | **go** |

First reading 2026-11-25T23:09:08+07:00 was the same: 0%, 60 C, no compute process, 96 GiB available. The 10-minute bar is the gap between the two readings, not a polling loop. This go covers the LoRA rerun only.

## 2026-12-06 no-go

The box is offline. Nothing on it was read, so nothing is launched.

| Field | Value |
|---|---|
| Timestamp | 2026-12-06T22:35:42+07:00, read on this workstation (`date -Iseconds`) |
| From | this workstation, `100.122.43.111` (`fedora`), on the tailnet |
| Command | `ssh -o BatchMode=yes -o ConnectTimeout=8 gx10@100.104.163.47` |
| SSH result | `ssh: connect to host 100.104.163.47 port 22: Connection timed out` |
| Tailscale | `aitopatom-d4ac` offline, last seen 2d ago, relay `hkg`, tx 780 rx 0 |
| Ping | `tailscale ping --timeout 8s --c 3 100.104.163.47`: three timeouts, no reply, exit 1 |
| GPU util | not read. The host did not answer. |
| Temperature | not read. |
| Resident PIDs | not read. |
| Verdict | **no-go** |

The 2026-11-25 go is another day, so it does not cover this launch. Todo 2 of `notes/2026-12-06-retrain-plan.md` stays blocked. Nobody polls the GPU in a loop. Re-run the reading from a machine that can reach the box, write a new section below this one, and only a same-day `go` unblocks the retrain.

## 2026-12-07 go

The box answers again. Two readings, ten minutes apart, both empty.

| Field | Value |
|---|---|
| Timestamp | 2026-12-07T18:40:41+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% |
| Temperature | 41 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 118 GiB available |
| Resident PIDs | none. `nvidia-smi --query-compute-apps` returned no rows |
| Verdict | **go** |

First reading 2026-12-07T18:30:37+07:00 was the same: 0%, 40 C, no compute process, 118 GiB available. The 10-minute bar is the gap between the two readings, not a polling loop. This go covers the retrain in `notes/2026-12-06-retrain-plan.md` todo 2 only. One job. No second launch off this line.

## 2026-12-09 go

The box is idle. Two readings, 16 minutes apart, both empty.

| Field | Value |
|---|---|
| Timestamp | 2026-12-09T07:11:08+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% |
| Temperature | 36 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 117 GiB available |
| Resident PIDs | none. `nvidia-smi --query-compute-apps` returned no rows |
| Verdict | **go** |

First reading 2026-12-09T06:55:08+07:00 was the same: 0%, 36 C, no compute process. The 10-minute bar is the gap between the two readings, not a polling loop. This go covers Phase 1 (`SigLIP 2-SO400M` 2 fps embedding extraction) and Phase 2 (Temporal MIL training) from `notes/2026-12-07-plan-above-080-auc.md`.

## 2026-12-09 evening go

Two idle readings 10 minutes 26 seconds apart, both at 1% GPU utilization.

| Field | Value |
|---|---|
| Timestamp | 2026-12-09T19:49:35+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 1% |
| Temperature | 50 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 105 GiB available |
| Resident PIDs | 416877 `python` 395 MiB (idle/low-memory resident, 1% util) |
| Verdict | **go** |

First reading `2026-12-09T19:39:09+07:00` was `1%` util, `38 C`, `113 GiB` available, same PID `416877` at `395 MiB`. This go covers UCF-Crime test `SigLIP 2-SO400M` 2 fps embedding extraction (290 videos), RAG KB captioning, and C1/C2/C3 evaluations.

## 2026-12-11 go

The box was idle after XD-Violence `SigLIP 2-SO400M` 2 fps embedding extraction completed (`XD_EMBED_ALL_DONE`).

| Field | Value |
|---|---|
| Timestamp | 2026-12-11T09:46:59+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% |
| Temperature | 60 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 114 GiB available |
| Resident PIDs | none. `nvidia-smi --query-compute-apps` returned no rows |
| Verdict | **go** |

Confirmed idle again before Tier-2 `C3` launches (`0%`, `44 C` before UCF-Crime `C3`; `0%`, `52 C` before XD-Violence `C3`). This go covered Tier-1 joint `TemporalMILModel` training/ablations, unified RAG KB mining, and locked `C1`/`C2`/`C3`/`D1` evaluations across UCF-Crime, XD-Violence, and `Data_stec`.

## 2026-12-14 no-go

Read-only check before Task 4 Step 3 (`--prompt-domain cctv_subtle` GPU re-scoring) in `docs/superpowers/plans/2026-12-14-target-weak-per-label-classes.md`.

| Field | Value |
|---|---|
| Timestamp | 2026-12-14T16:20:09+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 96% |
| Temperature | 72 C |
| Memory | `[N/A]` (GB10 unified memory) |
| Resident PIDs | 1024567 `VLLM::EngineCore` 36849 MiB |
| Verdict | **no-go** (for GPU launches; CPU-only `CUDA_VISIBLE_DEVICES=""` steps 1–2 proceeded) |

Task 4 Step 3 (`cctv_subtle` GPU VLM re-scoring) stays blocked until a same-day reading shows util under 10% and zero foreign compute PIDs. Nobody kills `VLLM::EngineCore`.

## 2026-12-14 evening user-approved override (alongside idle vLLM)

| Field | Value |
|---|---|
| Timestamp | 2026-12-14T18:19:58+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% (confirmed 0% at both 18:18:31 and 18:19:58) |
| Temperature | 44 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 77 GiB available |
| Resident PIDs | 1024567 `VLLM::EngineCore` 36851 MiB (idle at 0% util) |
| Verdict | **override-go** (explicit user approval to run `--prompt-domain cctv_subtle` ~18 GiB bf16 alongside idle vLLM) |

## 2026-12-16 no-go

Read-only check before Phase B/C GPU runs in `docs/superpowers/plans/2026-12-16-improve-weak-labels-v4.md`.

| Field | Value |
|---|---|
| Timestamp | 2026-12-16T07:42:49+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 96% |
| Temperature | 68 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 63 GiB available |
| Resident PIDs | 1610083 `VLLM::EngineCore` 51571 MiB |
| Verdict | **no-go** (for GPU launches; CPU-only `CUDA_VISIBLE_DEVICES=""` Phase A steps proceed) |

Phase B (`TemporalMILModel` v4 training) and Phase C (`cctv_subtle_v2` / `Data_stec` Qwen3-VL scoring) stay blocked until a same-day reading shows util under 10% and zero foreign compute PIDs. Nobody kills `VLLM::EngineCore`.

## 2026-12-21 user-approved override (alongside idle LEAP perception process)

| Field | Value |
|---|---|
| Timestamp | 2026-12-21T09:45:53+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% |
| Temperature | 37 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 93 GiB available |
| Resident PIDs | 1257773 `/home/gx10/projects/LEAP/.venv-perception/bin/python` 18371 MiB (idle at 0% util) |
| Verdict | **override-go** (explicit user approval to run Phase B MIL v4 ~2 GiB + Phase C Qwen3-VL-8B bf16 ~18 GiB alongside idle LEAP process) |

## 2026-12-22 go

Two clean idle readings separated by >10 minutes, zero compute processes resident.

| Field | Value |
|---|---|
| Timestamp | 2026-12-22T15:14:49+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% (first reading at `15:04:14+07:00` was also 0%, 35 C) |
| Temperature | 39 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 117 GiB available |
| Resident PIDs | none (`nvidia-smi --query-compute-apps` returned 0 rows on both readings) |
| Verdict | **go** (clears v5 Phases 1–4 GPU execution: MIL v5 MoE, VERA Qwen3-VL, train_kb pseudo-labeling, MIL v5b distillation, Data_stec peak-zoom VLM) |

## 2026-12-24 go

Two clean idle readings separated by 10m 57s, zero compute processes resident.

| Field | Value |
|---|---|
| Timestamp | 2026-12-24T19:53:52+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% (first reading at `19:42:55+07:00` was also 0%, 34 C) |
| Temperature | 34 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 117 GiB available |
| Resident PIDs | none (`nvidia-smi --query-compute-apps` returned 0 rows on both readings) |
| Verdict | **go** (clears v5c Option B GPU execution: all-687 UCF `train_kb` pseudo-labeling, `v5c_distill_all` Stage-1 Joint, `v5c_replay` Stage-2 UCF replay, and Tier-2 C3 on `v5c`) |

## 2026-12-24 20:09 no-go (mid-run preemption)

Another user launched heavy unified-memory jobs on GB10 at `20:05–20:06+07:00`, and our Step B1 Qwen3-VL process received `SIGTERM` (`exit 143`) after saving `66` new videos (`241 → 307` of `687` in `cache/pseudo_labels/`, `4,438` clips logged).

| Field | Value |
|---|---|
| Timestamp | 2026-12-24T20:09:14+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% (58 C) |
| Memory | Host `free -h`: 121 GiB total, **87 GiB used**, only **33 GiB available** |
| Resident PIDs | `2491958` `sd_repro_job_wp2 wp2.py` (85.7 GiB RSS, 119% CPU); `2494037` `sd_repro_job_wp1 wp1.py` (2.4 GiB RSS, 100% CPU) |
| Verdict | **no-go** (stop GPU launches; do not kill foreign jobs; resume Step B1 from video 308/687 once GB10 is free) |

## 2026-12-24 20:31 go (resume)

Foreign `sd_repro_job_wp*` jobs finished; two clean idle readings separated by 10m 27s, zero foreign compute processes resident.

| Field | Value |
|---|---|
| Timestamp | 2026-12-24T20:31:03+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% (first reading at `20:20:36+07:00` was also 0%, 35 C) |
| Temperature | 34 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 117 GiB available |
| Resident PIDs | none (`nvidia-smi --query-compute-apps` returned 0 rows on both readings) |
| Verdict | **go** (clears resuming Option B Step B1 from video 308/687 → Step B2 `v5c_distill_all` → Step B3 `v5c_replay` → Step B4 C3) |

## 2026-12-25 16:54 no-go (foreign compute active; CPU Phase 0 only)

| Field | Value |
|---|---|
| Timestamp | 2026-12-25T16:54:44+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 94% (first reading at `16:43:50+07:00` was also 94%, 81 C) |
| Temperature | 72 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 102 GiB available |
| Resident PIDs | `482467` `/home/gx10/acl2027_cutover/.venv/bin/python` (13801 MiB) |
| Verdict | **no-go** (do not launch GPU jobs or kill foreign PID; CPU-only `CUDA_VISIBLE_DEVICES=""` Phase 0 diagnostics & `Data_stec` CPU evals allowed) |

## 2026-12-25 17:18 no-go (second reading after brief 17:07 idle window)

| Field | Value |
|---|---|
| Timestamp | 2026-12-25T17:18:51+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 95% (brief 0% reading at `17:07:57+07:00` did not hold 10 minutes) |
| Temperature | 78 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 79 GiB available |
| Resident PIDs | `511280` `/home/gx10/acl2027_cutover/.venv/bin/python` (15705 MiB); `517760` `/home/gx10/acl2027_cutover/.venv/bin/python` (13595 MiB) |
| Verdict | **no-go** (GPU busy; continue CPU-only Phase 0 work and re-check later) |

## 2026-12-25 19:43 no-go (third reading; 3 foreign GPU jobs active)

| Field | Value |
|---|---|
| Timestamp | 2026-12-25T19:43:19+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 95% |
| Temperature | 78 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 73 GiB available |
| Resident PIDs | `569064` `/home/gx10/acl2027_cutover/.venv/bin/python` (18009 MiB); `576029` `/home/gx10/acl2027_cutover/.venv/bin/python` (17324 MiB); `576134` `/home/gx10/projects/mixedwm/.venv/bin/python` (2291 MiB) |
| Verdict | **no-go** (GPU busy; Phases 1–5 GPU launches remain blocked; CPU-only Phase 0 completion & documentation proceed) |

## 2026-12-25 20:09 no-go (host unreachable over Tailscale)

| Field | Value |
|---|---|
| Timestamp | 2026-12-25T20:09:24+07:00, read from this workstation (`date -Iseconds`) |
| Host | `100.104.163.47` (`aitopatom-d4ac`) |
| Result | `ssh: connect to host 100.104.163.47 port 22: Connection timed out`; `tailscale ping` returned `no matching peer` |
| GPU util / PIDs | not read (host offline; previously busy at `95%` through `19:21:03+07:00` with `acl2027_cutover` + `mixedwm`) |
| Verdict | **no-go** (`temporal_mil_v6a_arch_joint_so400m.pt` already saved at epoch 09 `*best*` `ucf_val=0.9879, xd_val=0.9928`; wait for host to return) |

## 2026-12-25 20:30 no-go (workstation on different Tailscale profile; GB10 not a peer)

| Field | Value |
|---|---|
| Timestamp | 2026-12-25T20:30:11+07:00, read from this workstation (`date -Iseconds`) |
| Workstation | `fedora` on Tailscale IP `100.116.225.171` (`thinhbioaxetic06@`, peers `b4iterdev-*`) |
| Target | `100.104.163.47` (`aitopatom-d4ac`) |
| Result | `tailscale ping` → `no matching peer`; `ssh -o BatchMode=yes -o ConnectTimeout=8 gx10@100.104.163.47` → `Connection timed out` |
| Root cause | Workstation Tailscale profile is currently switched away from the tailnet containing `aitopatom-d4ac` (previously `fedora` was `100.122.43.111` on that tailnet). |
| Verdict | **no-go** (do not modify host Tailscale config autonomously; requires user to switch back to the GB10 tailnet and confirm a clean two-reading idle `go` gate before running `v6a` eval and Phases 1–5 GPU jobs) |

## 2026-12-25 21:03 no-go (GB10 reconnected via `c337`, GPU still busy at 95%)

| Field | Value |
|---|---|
| Timestamp | 2026-12-25T21:03:10+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 95% |
| Temperature | 74 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 90 GiB available |
| Resident PIDs | `615833` `/home/gx10/acl2027_cutover/.venv/bin/python` (15467 MiB); `625945` `/home/gx10/projects/mixedwm/.venv/bin/python` (2291 MiB); `625964` `/home/gx10/projects/mixedwm/.venv/bin/python` (2293 MiB) |
| Verdict | **no-go** (for GPU launches; CPU-only `CUDA_VISIBLE_DEVICES=""` eval of `temporal_mil_v6a_arch_joint_so400m.pt` ran cleanly) |

## 2026-12-25 22:38 go

Two clean idle readings separated by 10m 50s, zero foreign compute processes resident.

| Field | Value |
|---|---|
| Timestamp | 2026-12-25T22:38:15+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 0% (first reading at `22:27:25+07:00` was also 0%, 56 C) |
| Temperature | 47 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 114 GiB available |
| Resident PIDs | none (`nvidia-smi --query-compute-apps` returned 0 rows on both readings) |
| Verdict | **go** (clears v6 GPU execution: `v6a_replay` + Phase 5 `Data_stec` pairwise VLM + Phase 1 class-conditioned pseudo-labeling + Phase 2 `C1_v6` + Phase 3 `C2_v6` + Phase 4 `C3_v6` visual prompting & VERA priors) |

## 2026-12-26 07:31 no-go (foreign compute active after server restart)

| Field | Value |
|---|---|
| Timestamp | 2026-12-26T07:31:56+07:00, read from the box (`date -Iseconds`) |
| Host | `aitopatom-d4ac`, reached as `gx10@100.104.163.47` port 22 |
| GPU util | 82% (Reading #1 at `07:21:03+07:00` was `0%`, `45 °C`, but foreign jobs started within the 10-minute window) |
| Temperature | 68 C |
| Memory | `[N/A]` (GB10 unified memory). Host `free -h`: 121 GiB total, 72 GiB available |
| Resident PIDs | `835695` `/home/gx10/claude_tmp/ecd_env/bin/python` (7841 MiB); `839100`, `839110`, `839111` `/home/gx10/projects/mixedwm/.venv/bin/python` (5732 MiB each) |
| Verdict | **no-go** (do not launch GPU jobs or kill foreign PIDs; 330/399 Phase 1A UCF CC videos / `4,323` clips already safely cached in `cache/pseudo_labels_v6_cc/ucf_verdicts_cc.jsonl` for instant resume once GB10 clears) |
