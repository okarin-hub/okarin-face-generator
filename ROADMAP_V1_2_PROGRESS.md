# Roadmap & Progress Log — Okarin Face Generator `v1.2.0` (Pasca-`v1.1.0`)

> **INSTRUKSI WAJIB UNTUK AGENT BERIKUTNYA (Claude / Antigravity / AI Kolaborator):**
> 1. **WAJIB BACA file ini dulu** sebelum mengubah kode agar tidak mengulang pekerjaan atau melanggar aturan arsitektur (terutama aturan DirectML/INT8, GUI zero-heavy-import, dan `git` hygiene).
> 2. **WAJIB PERBARUI file ini** setiap selesai satu tahap atau sub-tugas (perbarui tabel status, commit hash, temuan/benchmark baru, file yang diubah, dan bagian "Langkah Berikutnya") sehingga estafet antar-sesi / antar-AI selalu mulus tanpa kehilangan konteks.
> 3. **Aturan keras repositori**:
>    - Branch aktif: `v2-ai` (`v1.1.0` = tag `v1.1.0`, commit `677e367`).
>    - **JANGAN** pernah sentuh/hapus folder user: `proyek/`, `HASIL/`, `work/`, `D:\Games\...`, atau file untracked `lembar_*.jpg`. Uji selalu di `tempfile.TemporaryDirectory`.
>    - **GUI zero-heavy-import rule**: `gui.py`, `batch.py`, `viewport.py`, `tex_editor.py`, `storage_mgr.py`, `tape.py`, `aging.py`, `ai_device.py`, `icons.py`, `lang.py` **TIDAK BOLEH** mengimpor `fit|beard|landmarks|mediapipe|matplotlib|torch|onnxruntime` di top-level (wajib lolos `python dev\smoke_gui.py` di Python global 3.14!).
>    - **DirectML rule**: Semua model ONNX FP32/FP16 lewat `ai_device.create_session(..., allow_gpu=True)` yang memakai **satu global `_DML_LOCK`** lintas sesi (mencegah `0x887A0006 DXGI_ERROR_DEVICE_HUNG`). Model dynamic-INT8 (`dinov2_small_q.onnx`) **WAJIB** `allow_gpu=False` (DirectML crash native `0xC0000005` pada INT8 dinamis).
>    - Lingkungan Python:
>      - `.venv\Scripts\python.exe` (Python 3.14.7 + **`onnxruntime-directml 1.24.4`**, headless — tanpa `PySide6`) → untuk uji GPU DirectML (RTX 3060 Ti 8 GB) & pipeline `fit.py`.
>      - `.venv-build\Scripts\python.exe` (Python 3.14.7 + `PySide6` + `onnxruntime` CPU-only + `PyInstaller`) → untuk uji GUI fallback CPU & build rilis (`packaging\build_release.py`).
>      - `python` (Global Python 3.14 + `PySide6`, tanpa `onnxruntime`/`matplotlib`) → untuk uji `dev\smoke_gui.py` zero-heavy-import.

---

## Ringkasan Status Tahapan (`v1.1.0` → `v1.2.0`)

| Tahap | Fokus Pekerjaan | Status | Commit | Catatan Singkat |
|---|---|---|---|---|
| **Pra-syarat (`v1.1.0`)** | Rilis `v1.1.0` (Dual-Mode AI Hybrid, Aging 3D, Storage Manager, Sports Tape 3D, Bundled Skin, Mirror Rambut, Full Audit) | **SELESAI** | `677e367` (tag `v1.1.0`) | Sudah push `origin/v2-ai` + tag `v1.1.0`. ZIP lokal `released\OkarinFaceGenerator-v1.1.0.zip` (`381,3 MB`) siap unggah ke GitHub Releases. |
| **Tahap A** | Fondasi GPU DirectML Universal (`ai_device.py`) + Tab 07 toggle + Benchmark RTX 3060 Ti vs CPU | **SELESAI** | `f82d514` | Depth V2 `3,66×`, HairNet `3,06×`, 4-thread `2,72×`, paritas `max_abs <= 2e-6`, global `_DML_LOCK`, 3 env tes lulus 100%. |
| **Tahap B** | **Face-Parsing 512×512 ONNX** (`faceparse.py`, BiSeNet ResNet18 CelebAMask-HQ 19 kelas): filter **anting** di `ears.py` + masker rambut/fade 512px lebih tajam di `texproj.py`/`hairsculpt.py` | **SELESAI** | *(lihat `git log -1`)* | `20,4 ms` DirectML (`4,0×`) vs `81,4 ms` CPU; Julian (`-2,4 mm`) & Gabriel (`-1,8/-9,0 mm`) bersih, Teja `0,00 mm` FP; 10/10 tes di 3 env lulus! |
| **Tahap C** | **Upgrade AI Rambut** (Training/kalibrasi di RTX 3060 Ti untuk ikal longgar/ketat/lurus + high skin-fade + tinggi jambul) + **Perbaikan Multi-Sudut v2** (koreksi samping 90°/belakang 180° tanpa merusak siluet depan) + opsional transfer tekstur telinga bersih dari foto samping | **BERIKUTNYA (MULAI DI SINI)** | — | Lihat rincian teknis Tahap C di bawah. |
| **Tahap D** | **Penuaan / Keriput 3D v2** (preset usia 30/40/50+, kontrol zona terpisah, efek **Uban** rambut/alis/jenggot) + **Sports Tape 3D v2** (posisi/tinggi fleksibel, sleeve, detail kain lanjutan) + polesan UI (thumbnail di `storage_mgr.py`, Dual-Mode/Mirror di `batch.py`, bersihkan 23 duplikat historis `lang.py`) | **BELUM** | — | Lihat rincian teknis Tahap D di bawah. |

---

## Detail Lengkap Tahap A (SELESAI — Commit `f82d514`)

- **File baru**: `ai_device.py`
- **File diubah**: `depthface.py`, `peshair.py`, `peshair_infer.py`, `hairsculpt.py`, `hairmatch.py`, `gui.py`, `batch.py`, `lang.py`, `storage_mgr.py`, `packaging/facebuilder.spec`, `dev/test_rakit.py`, `dev/smoke_gui.py`, `CHANGELOG.md`.
- **Arsitektur kunci**:
  - `ai_device.create_session(model_path, allow_gpu=True, intra_threads=None, name=None, mode_override=None)` → mengembalikan `SafeSession`.
  - Memakai **satu global `_DML_LOCK`** (karena DirectML berbagi satu command queue D3D12 per proses; lock per-sesi sebelumnya memicu `0x887A0006 DXGI_ERROR_DEVICE_HUNG` saat `depth_v2` & `pes_hairnet` dipanggil paralel dari 4 thread!).
  - Fallback otomatis ke CPU saat init gagal maupun saat runtime error (termasuk flag `_DML_BROKEN` bila terjadi DXGI device-hung).
  - `peshair._get_depth_session(use_dml=None)` kini berbagi sesi tunggal `depthface._session()` (hemat ~94 MB RAM/VRAM).
  - `gui.py` Tab 07 menampilkan dropdown `Akselerasi AI (GPU / CPU)` (`auto` / `cpu`) + status hardware instan via `winreg` (`< 1 ms`), mengirim `OKARIN_GPU` ke `PersistentWorker`, `BatchDialog`, & `QProcess`.
- **Benchmark terukur (RTX 3060 Ti 8 GB DirectML vs CPU)**:
  - `depth_v2_518` raw: `447,8 ms → 88,1 ms` (**`5,08×`**, `cos = 1.000000`)
  - `pes_hairnet` raw: `11,8 ms → 4,45 ms` (**`2,66×`**, `cos = 1.000000`)
  - `depthface.predict` warm: `446,3 ms → 122,1 ms` (**`3,66×`**, `max_abs = 0.000000`)
  - `peshair_infer.predict_groom` warm: `473,1 ms → 154,6 ms` (**`3,06×`**, `max_abs = 0.000001`)
  - 4-thread parallel stress: `2.142 ms → 787 ms` (**`2,72×`**, 0 crash)
  - Full `fit.py` Dual-Mode cold: `67,1 s` (CPU) vs `66,6 s` (DirectML), hasil identik (`variants=['nonrakit', 'rakit']`, `active=rakit`).
- **Verifikasi lulus**:
  - `.venv\Scripts\python.exe dev\test_rakit.py` → PASS (`dml=True`)
  - `.venv-build\Scripts\python.exe lang.py`, `dev\test_rakit.py` (`dml=False`), `dev\smoke_gui.py` (28/28) → PASS
  - `python dev\smoke_gui.py` (Global Python 3.14) → 28/28 PASS

---

## Detail Lengkap Tahap B — Face-Parsing 512×512 ONNX (SELESAI)

### Yang Sudah Dibangun & Terverifikasi
- **File baru**: `faceparse.py`, `models/faceparse/MODEL_CARD.md`, `dev/get_faceparse_model.py`, (binary lokal `models/faceparse/resnet18.onnx` 50,7 MB sudah terunduh di disk dan di-`.gitignore` agar repo tetap ramping; otomatis ikut dibundel ke rilis oleh `facebuilder.spec`).
- **File diubah**: `ears.py`, `texproj.py`, `hairsculpt.py`, `packaging/facebuilder.spec`, `packaging/THIRD_PARTY_NOTICES.txt`, `.gitignore`, `dev/test_rakit.py`, `CHANGELOG.md`.
- **Kecepatan terukur**:
  - CPU: **`81,43 ms`** per foto 512×512 (di-cache LRU per gambar, jadi hanya jalan 1× per build).
  - DirectML (RTX 3060 Ti): **`20,38 ms`** (**`4,00×` lebih cepat**).
- **QC Visual Filter Anting di `ears.py`** (aturan krusial hasil QC: hanya memotong komponen `EARRING` yang **eksterior/menyentuh latar belakang** `back > 0,45` dengan puncak `>= 0,78`, sehingga stud dalam / kilap specular kulit di dalam cuping tidak pernah terpotong!):
  - **Julian Guevara** (anting hoop emas di telinga kiri / imgR): `lobe_y` `-2,40 mm` (hoop terpotong bersih; stud kecil di dalam cuping kanan tetap utuh `+0,30 mm`).
  - **Gabriel Silva** (anting kotak berlian besar di kedua telinga): `lobe_y` `-1,80 mm` (kanan) dan `-9,00 mm` (kiri) — keduanya terpotong bersih!
  - **Teja Paku Alam** (telinga polos ber-kilap cahaya studio): **`+0,00 mm` / `+0,00 mm`** (0% false positive!).
- **Integrasi Masker 512px (`faceparse.refine_hair_skin`)**:
  - Terpasang di `texproj.photo_mask()` (menyingkirkan kebocoran rambut buram 256px di dahi/pelipis/alis + membuang anting dari proyeksi kulit) dan `hairsculpt._detect_photo_skin_fade()`.
- **Verifikasi lulus 10/10 di 3 lingkungan**:
  - `.venv` (DirectML): `dev\test_rakit.py` (28/28, `faceparse_512 -> DmlExecutionProvider`) + `dev\test_ear_shape.py` → PASS
  - `.venv-build` (CPU fallback): `lang.py`, `test_skin_tex.py`, `test_rakit.py`, `test_sweep.py`, `test_ears.py`, `test_ear_shape.py`, `smoke_gui.py` (28/28) → PASS
  - Global Python 3.14: `dev\smoke_gui.py` (28/28) → PASS

### Catatan Penting Untuk Agent Berikutnya (Claude / Sesi Lanjutan) Saat Memulai Tahap C
1. **Jangan mengaktifkan `ear_shape` jadi default ON** dulu sebelum uji cepat 10–15 foto frontal beragam (atau biarkan tetap opt-in sampai user puas hasil in-game).
2. **`models/faceparse/resnet18.onnx` SUDAH ADA di disk** (`53.205.364` bytes), jadi Tahap C bisa langsung memanggil `faceparse.parse(rgb, lm)` (`20 ms` di RTX 3060 Ti!) untuk mendapatkan peta 19-kelas 512×512 (termasuk `HAIR`, `SKIN`, `L_EAR`, `R_EAR`, `EARRING`, `HAT`) sebagai fitur input Neural Hair Analyzer!
3. **Peringatan kelas `HAT (18)` pada `resnet18.onnx`**: pada foto rambut gimbal/tebal seperti `dev/testset/701961`, kelas `HAT` bisa aktif di sebagian rambut atas (`11.271 px`), jadi JANGAN langsung mengurangkan `HAT` dari `HAIR` tanpa pemeriksaan kontekstual.
4. **INGAT**: Setelah menyelesaikan setiap sub-tugas di Tahap C / D, **WAJIB perbarui tabel status, commit hash, benchmark, dan catatan di file `ROADMAP_V1_2_PROGRESS.md` ini**!

---

## Rencana Tahap C & Tahap D (Untuk Dilanjutkan Setelah Tahap B)

### Tahap C — Upgrade AI Rambut (Training di RTX 3060 Ti) & Multi-Sudut v2
1. **Perbaikan Multi-Sudut v2 (`hair_multi_view`)**:
   - Masalah tercatat di `CHANGELOG.md`: saat ini foto samping/belakang memperbaiki siluet samping (`0,64–0,71`) tetapi menurunkan siluet depan (`0,49–0,66`).
   - Solusi: pisahkan zona deformasi (foto samping 90° hanya memodifikasi wilayah lateral/belakang `z < ear_z + 15 mm`, foto belakang 180° hanya wilayah tengkuk/occiput, dan setiap langkah wajib menjaga siluet tampak depan tidak turun > `0.01`).
2. **Training / Kalibrasi Multi-Head Hair Analyzer di RTX 3060 Ti**:
   - Gunakan 6.000–12.000 donor PES (`library/thumbs` + `pes_hair_bank.npz`) untuk melatih head ringan (PyTorch CUDA sementara di env training terpisah → export ONNX ~5–15 MB) di atas fitur DINOv2 + Face-Parsing 512px:
     - Membedakan akurat: `straight` / `wavy` / `loose_curly` / `tight_curly_afro` / `dreads` (mengganti `curly_probe.npz` + `curl_ratio` Sobel yang rapuh).
     - Memprediksi presisi tinggi mahkota (`crown_height`), tingkat `skin_fade` (`none/low/mid/high`), dan panjang poni.
3. **Transfer Tekstur Telinga Bersih (opsional dari foto samping 90°)**:
   - Menyamakan tone & membersihkan noda telinga bawaan base pada UV telinga saat foto samping tersedia.

### Tahap D — Fitur Polish v1.2.0
1. **Penuaan / Keriput 3D v2 (`aging.py`, `texproj.py`, `gui.py`)**:
   - Preset usia cepat (*30-an / 40-an / 50-an+*), kontrol zona opsional, dan opsi **Efek Uban** (rambut, alis, jenggot beruban natural).
2. **Sports Tape 3D v2 (`tape.py`, `gui.py`)**:
   - Posisi/tinggi perban fleksibel, pola tambahan (*Elbow/Forearm Sleeve*), dan opsi normal/roughness kain bila patch mendukung.
3. **Workflow UI & Kebersihan**:
   - Thumbnail wajah kecil (`preview_<id>.png`) di daftar `storage_mgr.py`.
   - Pemilih cepat **Non-Rakit vs Rakit** & tombol **`↔ Mirror Rambut`** langsung di *Live 3D QC Inspector* `batch.py`.
   - Bersihkan 23 kunci duplikat historis di `lang.py` (`lang.EN`).
   - Pertimbangkan build `.venv-build` dengan `onnxruntime-directml` saat merilis `v1.2.0` agar user exe rilis juga langsung mendapat akselerasi DirectML (ukur kenaikan ukuran ZIP dulu; saat ini `DirectML.dll` ~18,5 MB uncompressed / ~7 MB ZIP!).

---

## Perintah Verifikasi Standar (Wajib Lolos Sebelum Setiap Commit)

```powershell
# 1. Pipeline + DirectML GPU (.venv)
.venv\Scripts\python.exe dev\test_rakit.py

# 2. Seluruh suite tes + CPU fallback (.venv-build)
foreach ($t in @("lang.py", "dev\test_skin_tex.py", "dev\test_rakit.py", "dev\test_sweep.py", "dev\test_ears.py", "dev\test_ear_shape.py", "dev\smoke_gui.py")) {
    .venv-build\Scripts\python.exe $t; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 3. GUI zero-heavy-import check (Global Python 3.14)
python dev\smoke_gui.py
```
