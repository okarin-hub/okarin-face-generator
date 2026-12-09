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
>      - `.venv-train\Scripts\python.exe` (Python 3.12.16 + `torch 2.6.0+cu124`, CUDA aktif di RTX 3060 Ti, + `onnx`; **tanpa** `onnxruntime`) → **hanya** untuk pelatihan GPU Tahap C, dan hanya bila disetujui pengguna. Paritas model hasil ekspor diuji di `.venv` dan `.venv-build`.
>    - **Data besar Tahap C** (build uji, folder sementara, fitur, checkpoint) disimpan di **`G:\Penyimpanan\Okarin_TahapC`**, **bukan** di drive I: (sisa ±2 GB). Hanya model final yang masuk `models/`.

---

## Ringkasan Status Tahapan (`v1.1.0` → `v1.2.0`)

| Tahap | Fokus Pekerjaan | Status | Commit | Catatan Singkat |
|---|---|---|---|---|
| **Pra-syarat (`v1.1.0`)** | Rilis `v1.1.0` (Dual-Mode AI Hybrid, Aging 3D, Storage Manager, Sports Tape 3D, Bundled Skin, Mirror Rambut, Full Audit) | **SELESAI** | `677e367` (tag `v1.1.0`) | Sudah push `origin/v2-ai` + tag `v1.1.0`. ZIP lokal `released\OkarinFaceGenerator-v1.1.0.zip` (`381,3 MB`) siap unggah ke GitHub Releases. |
| **Tahap A** | Fondasi GPU DirectML Universal (`ai_device.py`) + Tab 07 toggle + Benchmark RTX 3060 Ti vs CPU | **SELESAI** | `f82d514` | Depth V2 `3,66×`, HairNet `3,06×`, 4-thread `2,72×`, paritas `max_abs <= 2e-6`, global `_DML_LOCK`, 3 env tes lulus 100%. |
| **Tahap B** | **Face-Parsing 512×512 ONNX** (`faceparse.py`, BiSeNet ResNet18 CelebAMask-HQ 19 kelas): filter **anting** di `ears.py` + masker rambut/fade 512px lebih tajam di `texproj.py`/`hairsculpt.py` | **SELESAI** | `6a84530` | `20,4 ms` DirectML (`4,0×`) vs `81,4 ms` CPU; Julian (`-2,4 mm`) & Gabriel (`-1,8/-9,0 mm`) bersih, Teja `0,00 mm` FP; 10/10 tes di 3 env lulus! |
| **Tahap C** | **Upgrade AI Rambut** (Training/kalibrasi di RTX 3060 Ti untuk ikal longgar/ketat/lurus + high skin-fade + tinggi jambul) + **Perbaikan Multi-Sudut v2** (koreksi samping 90°/belakang 180° tanpa merusak siluet depan) + opsional transfer tekstur telinga bersih dari foto samping | **SELESAI (2026-12-04), tanpa fitur baru di aplikasi.** Target 1 berhenti di gerbang 1.0. Target 2 dihentikan pengguna setelah probe 2.2 tidak lolos. Target 3 ditunda | C0 `216498b`, C1 `6196ce8`, C4a `e360b22`, C4b `d5e2c2f`, penutupan `2a9a5e9` | Ruang lingkup **diperkecil** atas persetujuan pengguna. Lihat "Detail Tahap C" dan "Penutupan Tahap C" di bawah. |
| **Tahap D** | **Penuaan / Keriput 3D v2** (preset usia 30/40/50+, kontrol zona terpisah, efek **Uban** rambut/alis/jenggot) + **Sports Tape 3D v2** (posisi/tinggi fleksibel, sleeve, detail kain lanjutan) + polesan UI (thumbnail di `storage_mgr.py`, Dual-Mode/Mirror di `batch.py`, bersihkan 23 duplikat historis `lang.py`) | **SEDANG BERJALAN** — tugas kecil disetujui dan dikerjakan langsung; bagian besar menunggu rencana akhir disetujui | lihat tabel "Detail Tahap D" | Lihat "Detail Tahap D — Keputusan dan Sub-tugas" di bawah. |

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

## Detail Tahap C — Rencana yang Disetujui (C0, 2026-12-04)

**Asal rencana:** `planner` membuat draf, lalu Claude mengecek klaimnya ke kode (17 klaim cocok). Gemini mengkritik lewat `agy --mode=plan` (2 dari 2 panggilan), dan Claude mengecek kritik itu ke kode. **Pengguna menyetujui** rencana akhir. Rencana asli di bagian "Rencana Tahap C & Tahap D" di bawah tetap disimpan sebagai sejarah. **Bagian ini yang berlaku.**

### Ruang lingkup
| Target | Keputusan |
|---|---|
| **1. Multi-Sudut v2** | Dikerjakan pertama, dimulai dengan langkah 1.0 (ukur ulang di HEAD). |
| **2. Pembaca rambut** | **Hanya 3 kelas jenis rambut**: lurus/bergelombang, ikal/afro, gimbal/kepang. Fade, tinggi mahkota, poni, dan 5 kelas **tidak** dikerjakan. Mahkota dan poni sudah diukur dari geometri (`pred_top_q`, `rakit._measures`, `rakit.bangs_line`, `fit.crown_ratio`), sedangkan sambungan fade dan 5 kelas ke pemilih belum dirancang. |
| **3. Tekstur telinga dari foto samping** | **Ditunda.** Proyeksi foto samping ke telinga pernah dihapus karena telinga model jarang berada di tempat telinga foto (`CHANGELOG.md`, bagian v2 "foto depan tidak lagi mewarnai telinga"). Pembersihan noda telinga base bisa jadi tugas kecil di Tahap D. |

### Aturan data
- Folder pengguna (`proyek/`, `HASIL/`, `work/`, dan `I:\File Editing\PES Editing\Face Making\Project Face Mod Studion`) **hanya dibaca**. File yang dibutuhkan disalin ke `G:\Penyimpanan\Okarin_TahapC`. Build uji memakai ID `99999`.
- Kriteria ditulis dan di-commit **sebelum** data akhir dibuat atau dibuka. Kriteria tidak boleh dilonggarkan, data akhir hanya dibuka sekali, dan data desain dipisah dari data akhir. **Satu syarat gagal berarti tidak dipasang**, kodenya di-revert, dan kegagalannya dilaporkan.
- Fitur baru **mati sejak awal**. Saat mati, hasilnya harus sama persis dengan commit sebelumnya, dibuktikan pada build nyata.

### Ukuran yang dipakai (sama dengan aplikasi)
- **Siluet depan:** `seg_front` dari `rakit.judge_compare(rakit.judge_features(foto), rakit.judge_features(render))`. Render memakai `portrait.as_photo(face, size=384)`.
- **Skor samping/belakang:** rata-rata `rakit.view_scores(face, views)`, yaitu IoU rambut foto dibanding render lewat kamera tiap foto samping dan belakang.

### Target 1 — Multi-Sudut v2
**Kondisi kode di HEAD (sudah dicek).** Opsi `hair_multi_view` menjalankan tiga bagian:
- **(A)** Fade dibaca dari foto samping (`hairsculpt._detect_photo_skin_fade(extra_photos=...)`). Di Kualitas tinggi, `rakit.fade_from_sides` menggantikannya, tetapi di Non-Rakit tidak.
- **(B)** "Pillar 3" (`hairsculpt.sculpt_to_photo`) mendorong rambut ke luar di ruang 3D, dengan *falloff* smoothstep.
- **(C)** `fit.sculpt_back_hair_180` menggeser rambut belakang −18 sampai +42 mm, dengan *falloff* smoothstep dan tanpa cek skor.

**Langkah dan gerbang:**
- **1.0 Ukur ulang.** `dev/mv_ablation.py` menyalakan A, B, dan C satu per satu tanpa mengubah file aplikasi.
  - **Data desain:** 4 lembar `Project Face Mod Studion\Arema\4 Sisi` (Betinho, Julian, Matheus Blade, Pablo Oliviera), di-generate ulang dengan kode HEAD di G:. Ditambah 1–2 set rambut panjang atau mullet kalau pengguna punya.
  - **Varian:** Non-Rakit dengan donor tetap (tiap bagian A, B, C, dan semuanya), serta Kualitas tinggi dari ujung ke ujung (mati dan hidup). Build "mati" diulang untuk mengukur derau.
  - **Gerbang berhenti:** Target 1 dihentikan kalau tidak ada bagian yang menaikkan skor samping/belakang ≥ 0,02 di minimal 2 wajah, atau kalau setiap kenaikan itu selalu menurunkan siluet depan > 0,01. Gerbang ini dinilai pada build Non-Rakit donor tetap, karena Kualitas tinggi bisa berganti donor. Hasil Kualitas tinggi tetap dilaporkan.
- **1.1** Hanya bagian yang terbukti membantu yang diperbaiki. B hanya boleh menggeser ke arah depan-belakang (z), dan hanya rambut lebih dari 15 mm di belakang telinga, dengan smoothstep tetap dipakai. C dibatasi ke pita tengkuk tengah.
- **1.2 Penjaga tampak depan.** Setelah B dan setelah C, cakupan depan diukur dengan `hairfit.coverage` dan kamera depan. Pembandingnya selalu kondisi **sebelum langkah Multi-Sudut pertama**, sehingga penurunannya kumulatif. Ambangnya **0,005**. Kalau lewat ambang, langkah itu dibatalkan.
- **1.3** Kalau A merusak tampak depan, A dimatikan di kedua varian.

**Uji akhir Target 1 (dikunci).**
- **Data:** minimal **6 set 4 Sisi baru dari pengguna**: minimal 2 rambut panjang atau mullet, 2 fade pendek, dan 1 ikal. Claude tidak membukanya sebelum uji.
- **Build:** setiap wajah dibangun dari state yang sama, dengan opsi mati dan hidup, di Kualitas tinggi dan Non-Rakit.
- **Semua syarat harus lolos di setiap wajah:**
  - **F1:** siluet depan saat hidup ≥ saat mati − 0,01 di setiap wajah dan varian, dengan **median selisih ≥ 0**.
  - **F2:** skor samping/belakang naik rata-rata minimal **0,02**, membaik di **minimal 4 dari 6** wajah, dan tidak ada wajah yang turun lebih dari 0,01.
  - **F3:** pengguna menilai **tanpa tahu mana yang opsi hidup**, dari depan, kiri, kanan, dan belakang. Tidak boleh ada duri, lubang, rambut menembus kulit atau leher, atau rambut melayang. Versi opsi hidup juga tidak boleh lebih sering dinilai lebih buruk.
  - **F4:** saat opsi mati, hasil **sama persis** dengan commit sebelumnya di 2 wajah, salah satunya dengan foto samping dan belakang.

### Target 2 — Pembaca jenis rambut (3 kelas)
**Aturan label:**
- **Rubrik tertulis sebelum memberi label.** Batas antara bergelombang dan ikal longgar dijelaskan dengan contoh. Foto hasil upscale ditandai, lalu dikeluarkan dari uji akhir.
- **Label hanya dari pengguna**, tanpa melihat label Claude. 14 baris "label dari foto (Claude)" di `dev/testset/daftar.csv` tidak dipakai.
- **ID orang dibuat unik lintas folder.** Pembagian per orang memakai hash berbibit, sebelum analisis apa pun.
- **Jumlah:** set desain minimal 15 per kelas. Set akhir minimal 15 per kelas untuk lurus dan ikal, dan minimal 10 untuk gimbal. Kalau gimbal tidak mencapai 10, pembaca baru tidak dipakai untuk gimbal.

**Langkah dan gerbang:**
- **2.0 Pembanding.** Aturan pembaca sekarang: gimbal kalau `is_dreads`; ikal kalau `is_curly` atau `p_curly ≥ 0,5`; selain itu lurus. **Berhenti** kalau pembaca sekarang membuat kurang dari 3 kesalahan di set desain.
- **2.1 Cache fitur di G:.** DINOv2 INT8 di CPU dipakai seperti aplikasi. **Uji paritas:** vektor dari `.venv` (onnxruntime 1.24.4) dan `.venv-build` (1.32.0) dibandingkan pada minimal 10 foto. Cosinus harus ≥ 0,999, dan kelas yang ditebak harus sama.
- **2.2 Probe linear.** PCA (dipelajari dari set desain saja), lalu regresi logistik L2 numpy, dievaluasi leave-one-person-out. Render donor **tidak** dipakai untuk melatih. **Lanjut** kalau kesalahan desain turun minimal 40%.
- **2.3 Dampak ke pemilih rambut, masih di set desain.** Bonus ikal `st_pen` memakai label gaya donor (`st_db`), dan label itu tidak diubah. Ukur berapa donor terpilih yang berubah, lalu minta pengguna menilai A/B kecil. **Berhenti** kalau hampir tidak ada yang berubah.
- **2.4 Hanya kalau 2.2 gagal dan pengguna menyetujui:** latih MLP kecil di `.venv-train`, lalu ekspor ke ONNX FP32/FP16, **bukan** INT8 dinamis. Muat lewat `ai_device.create_session(allow_gpu=True)`.
- **2.5** Pasang di balik opsi yang mati sejak awal: kwarg `reader` di `pick_best_topology` dan kunci di `texproj.DEFAULTS`. Opsi ini juga disimpan di `optb_pick`, supaya donor dipilih ulang kalau opsinya berubah. Saat mati, npz tidak dimuat.
- **2.6** Uji akhir dijalankan sekali. Kalau lolos, pasang ke GUI, `batch.py`, `lang.py`, dan smoke test. Model yang dirilis adalah **model yang diuji**.

**Uji akhir Target 2 (dikunci). Semua syarat harus lolos:**
- **G1:** kesalahan turun minimal **40%** dibanding pembaca sekarang, dan macro-recall minimal **0,70**.
- **G2:** jumlah benar per kelas ≥ pembaca sekarang − 1. Foto lurus yang terbaca ikal **atau gimbal** tidak lebih banyak daripada pembaca sekarang.
- **G3:** minimal **6** donor terpilih berubah (kalau kurang, G3 gagal). Pengguna menilai A/B tanpa tahu mana yang baru, dan hasil baru harus menang di minimal **2/3** kasus. Donor yang dinilai **lebih buruk** di foto lurus paling banyak **10%**.
- **G4:** tambahan waktu ≤ **50 ms** per foto.
- **G5:** saat opsi mati, hasil sama persis di 3 wajah.

### Status sub-tugas Tahap C
| Sub-tugas | Status | Commit | Catatan |
|---|---|---|---|
| **C0** Rencana dan kriteria dikunci | **SELESAI** | `216498b` | Tidak ada kode yang berubah |
| **C1** `dev/mv_ablation.py` + hasil 1.0 | **SELESAI — gerbang BERHENTI** | `6196ce8` | Lihat "Hasil 1.0" di bawah. Opsi `hair_multi_view` **tetap mati**, dan kode aplikasi tidak berubah |
| **C2** Kode Target 1 (opsi mati) + bukti hasil sama persis | **DIBATALKAN** | — | Gerbang 1.0 tidak lolos |
| **C3** Hasil akhir Target 1, atau revert | **DIBATALKAN** | — | Set 4 Sisi baru dari pengguna tidak diperlukan untuk Tahap C |
| **C4** Rubrik, CSV label, pembanding | **SELESAI untuk set desain** — rubrik dan lembar label (C4a), label pengguna dan pembanding 2.0 (C4b) | C4a `e360b22`, C4b `d5e2c2f` | Lihat "Persiapan Target 2" dan "Hasil 2.0–2.2" di bawah |
| **C5** npz pembaca + sambungan ke pipeline (opsi mati) + tes | **DIBATALKAN** — probe 2.2 tidak lolos, dan pengguna memilih menghentikan Target 2 (tanpa pelatihan GPU 2.4) | — | |
| **C6** Hasil akhir Target 2, lalu GUI dan cek build rilis, atau revert C5 | **DIBATALKAN** | — | `Stok Baru` tidak pernah dibuka, jadi masih bisa dipakai sebagai data uji segar kelak |

**Di luar Tahap C (bug lama, ditemukan planner):** pilihan manual "Jenis rambut" di GUI mengubah `hairmatch.HAIR_TYPE`, tetapi `hairsculpt.pick_best_topology` tidak membacanya. Jadi di AI Hybrid 3D pilihan itu tidak berpengaruh.

### Hasil 1.0 — Multi-Sudut di HEAD (C1, 2026-12-04): gerbang BERHENTI
- **Cara:** `.venv\Scripts\python.exe dev\mv_ablation.py run G:\Penyimpanan\Okarin_TahapC\mv <4 lembar 4 Sisi>`. Setiap lembar dipecah dengan `fit.py prep` (depan, 2 profil, belakang), lalu di-generate penuh dengan kode `216498b` sebagai Non-Rakit dengan opsi mati. Langkah rambutnya diulang per varian di proses terpisah.
- **Keandalan ukuran:**
  - Build "mati" yang diulang memberi angka **persis sama**, jadi derau ukurnya 0.
  - Varian A+B+C lewat patch **sama persis** dengan aplikasi asli (`all`) di keempat wajah.
  - Donor tidak berubah di varian mana pun.
- **Non-Rakit, donor tetap (selisih terhadap opsi mati):**

| Wajah | Mati: depan / samping-belakang | A | B (Pillar 3) | C (belakang 180°) | Semua (aplikasi) |
|---|---|---|---|---|---|
| Betinho (162752) | 0,8032 / 0,7106 | +0,002 / +0,007 | +0,022 / +0,012 | +0,000 / +0,000 | +0,025 / +0,018 |
| Julian Guevara (152612) | 0,5624 / 0,6563 | 0 / 0 | **−0,085** / **+0,046** | +0,008 / +0,000 | −0,086 / +0,047 |
| Matheus Blade (128685) | 0,8162 / 0,5255 | 0 / 0 | **−0,031** / **+0,042** | 0 / +0,015 | −0,031 / +0,046 |
| Pablo Oliviera (46237) | 0,7893 / 0,6090 | 0 / 0 | +0,004 / +0,007 | −0,001 / −0,005 | +0,021 / +0,007 |

- **Kualitas tinggi (dari ujung ke ujung, donor sama di keempat wajah), mati → hidup:**
  - Betinho: depan 0,8657 → 0,8554 (−0,010), samping/belakang 0,7264 → 0,7388.
  - Julian: depan 0,7945 → 0,7417 (−0,053), samping/belakang 0,6078 → 0,6358.
  - Matheus: depan 0,8295 → 0,8014 (−0,028), samping/belakang 0,5540 → 0,5635.
  - Pablo: depan 0,8484 → 0,8261 (−0,022), samping/belakang 0,6994 → 0,7235.
- **Gerbang (dikunci di C0): BERHENTI.**
  - Hanya B yang menaikkan skor samping/belakang ≥ 0,02, yaitu di Julian dan Matheus. Di **kedua** wajah itu, siluet depan turun lebih dari 0,01 (−0,085 dan −0,031). Aturan C0 mewajibkan minimal satu kenaikan yang tidak merusak tampak depan.
  - A dan C tidak pernah mencapai +0,02.
  - Akibatnya **Target 1 berhenti**, `hair_multi_view` tetap mati, dan langkah 1.1–1.3 serta C2–C3 tidak dikerjakan.
- **Catatan untuk percobaan lain kelak (belum diuji, tidak boleh dianggap terbukti):**
  - Kenaikan B datang bersama penurunan tampak depan. Membatasi B ke arah depan-belakang (z) mungkin mengurangi kerusakan itu, tetapi juga bisa menghapus kenaikannya, karena kenaikan itu berasal dari dorongan ke samping.
  - Percobaan seperti ini butuh rencana baru, data 4 Sisi baru, dan kriteria baru.
  - Data dan log 1.0 ada di `G:\Penyimpanan\Okarin_TahapC\mv`.

### Persiapan Target 2 (C4a, 2026-12-04)
- **Rubrik:** `dev/hair_label_rubric.md`. Isinya kelas **L** (lurus/bergelombang), **I** (ikal/afro), **G** (gimbal/kepang), dan **X** (tidak dinilai). Batas L/I: lekukan yang berbalik arah dalam kurang dari ±2 cm, atau helai yang membentuk lingkaran. Rubrik juga menjelaskan rambut campuran dan rambut sangat pendek, cara memakai catatan `ragu`, dan aturan ID orang.
- **Lembar label:** `.venv\Scripts\python.exe dev\hair_label_sheet.py G:\Penyimpanan\Okarin_TahapC\label [folder foto baru]...`.
  - Hasilnya `label_rambut.csv` (UTF-8 BOM, pemisah `;`, bisa dibuka di Excel) dan `lembar_label_NN.jpg` (20 gambar kecil bernomor per lembar).
  - Kolom `label` sengaja kosong.
  - Saat dijalankan ulang, label, ID orang, dan catatan yang sudah diisi tetap ada, nomornya tidak berubah, dan foto baru ditambahkan di akhir (sudah diuji).
- **Survei foto yang boleh dibaca:**
  - Ada 101 file: `dev/testset` 24, `proyek/*/foto` 48, dan `Project Face Mod Studion` 29 (tanpa lembar 4 Sisi).
  - Setelah file yang sama digabung, tinggal **60 foto berbeda** dari kira-kira 55–60 orang. Dua di antaranya foto upscale.
  - Jumlah ini **kurang** dari kebutuhan rencana, yaitu sekitar 110–130 foto dari orang yang berbeda. Kelas gimbal kemungkinan paling sedikit.
- **Usulan perubahan pembagian data (MENUNGGU PERSETUJUAN PENGGUNA):**
  - Ambang `curl_ratio` pembaca sekarang pernah disetel memakai sekitar 41 foto dari kumpulan yang sama (`CHANGELOG.md`, entri `hairsculpt.curl_ratio`). Kalau foto lama dipakai untuk uji akhir, pembaca lama diuntungkan.
  - Karena itu diusulkan: **semua foto lama menjadi set desain, dan uji akhir hanya memakai foto baru** dari orang yang belum pernah dipakai. Ini menggantikan pembagian hash berbibit di C0. Ambang G1–G5 **tidak berubah**.
  - **Foto baru yang dibutuhkan untuk uji akhir:** minimal 15 lurus/bergelombang, 15 ikal/afro, dan 10 gimbal/kepang, dari orang yang berbeda, tampak depan, dan bukan hasil upscale.
  - Set desain juga perlu ditambah kalau ada kelas yang kurang dari 15 setelah pengguna memberi label.

### Hasil 2.0–2.2 (C4b, 2026-12-04)
- **Label dan pembagian data:**
  - Pengguna memberi label 60 foto lama: **L 37, I 14, G 4, X 5**. Foto 58 dan 59 adalah gambar tato, jadi diberi X ("jangan diikutkan").
  - Label disimpan di `dev/hair_labels_design.csv` (hanya nama file, tanpa alamat lengkap).
  - Pengguna menyiapkan **34 foto baru** di folder `Stok Baru` di root proyek (**jangan di-commit**). Foto itu ditambahkan ke lembar label sebagai nomor 61–94, **tanpa dibuka oleh Claude**, karena data akhir hanya dibuka sekali saat uji. Dengan menyiapkannya untuk uji akhir, pengguna dianggap memilih pembagian "foto lama untuk desain, foto baru untuk uji akhir".
  - Nomor 93 ("Zanaga") namanya mirip "Edoardo Zanaga" di foto lama. **Perlu dipastikan pengguna**: kalau orangnya sama, foto itu dikeluarkan dari uji akhir.
  - Set desain **kurang dari 15 per kelas** untuk I (14) dan G (4).
- **2.0 Pembanding (`dev/hair_reader_eval.py baseline`), gerbang LANJUT:**
  - Pembaca sekarang (`pick_best_topology`, dengan aturan kelas C0) **salah di 6 dari 55** foto desain, dengan macro-recall 0,872.
  - Lima kesalahan adalah rambut lurus yang dibaca ikal (foto 4, 6, 10, 39, 44), dan satu gimbal dibaca ikal (foto 9). Semua 14 foto ikal terbaca benar.
  - Angka ini **optimis untuk pembaca lama**, karena ambangnya pernah disetel memakai foto-foto yang sama.
- **2.1 Paritas fitur: GAGAL untuk INT8, LOLOS untuk FP32.**
  - Fitur yang dipakai sama dengan probe ikal aplikasi (`hairmatch.photo_curly`): DINOv2-small pada potongan rambut saja, dengan token kelas ditambah rata-rata token patch, lalu dinormalkan.
  - `.venv` (onnxruntime-directml 1.24.4) dibanding `.venv-build` (onnxruntime 1.32.0): **cosinus terendah 0,9914**, sedangkan syaratnya 0,999.
  - Penyebabnya sudah diuji: **gambar masukannya sama persis**, tetapi model **INT8 dinamis** dihitung berbeda oleh kedua versi onnxruntime. Model **FP32** (`dev/ai_models/dinov2_small.onnx`, tidak dibundel) memberi cosinus 1,000000 di kedua lingkungan. INT8 dibanding FP32 hanya bercosinus 0,91.
  - **Masalah lama di luar Tahap C:** probe ikal aplikasi yang sekarang (`pc`) berbeda sampai 0,028 antara versi pengembangan dan exe rilis. Keputusannya berpindah sisi di 2 dari 55 foto pada ambang 0,34, dan di 1 dari 55 pada ambang 0,5. Jadi exe rilis kadang membaca ikal berbeda dari versi pengembangan.
  - **Pilihan perbaikan, belum diputuskan:** samakan onnxruntime di rilis (rencana Tahap D sudah menyebut `onnxruntime-directml` untuk rilis), atau pakai DINOv2 FP32. Pilihan kedua menambah sekitar 88 MB.
- **2.2 Probe linear (penjajakan, karena set desain belum lengkap): TIDAK LOLOS.**
  - Pengaturannya ditetapkan sebelum melihat hasil: PCA 16 dimensi di dalam tiap lipatan, regresi logistik L2 dengan λ = 1 dan bobot kelas seimbang, dievaluasi leave-one-person-out. Probe hanya membedakan L dan I, sedangkan G tetap dari `is_dreads` lama. Sebelum dipakai, probe diuji pada data buatan dan akurasinya 99,5%.
  - **Hasil:** 9 kesalahan dengan fitur INT8 `.venv-build`, 11 dengan INT8 `.venv`, dan 11 dengan FP32. Pembaca lama hanya 6 kesalahan. Syaratnya kesalahan ≤ 3.
  - Probe membuat rambut lurus terbaca ikal sama seringnya dengan pembaca lama (5–6 foto), dan juga melewatkan 3–4 foto ikal yang terbaca benar oleh pembaca lama.

### Penutupan Tahap C (2026-12-04)
- **Keputusan pengguna: "Hentikan Target 2".** Probe linear 2.2 lebih buruk daripada pembaca lama (9–11 kesalahan, dibanding 6), dan pelatihan GPU 2.4 belajar dari jumlah contoh yang sama sedikitnya. Pembaca rambut lama tetap dipakai.
- **Hasil Tahap C:** tidak ada fitur baru di aplikasi, dan kode aplikasi tidak berubah sejak `6a84530`. Semua ukuran, data, dan kegagalan tercatat di atas.
- **Yang tersimpan untuk dipakai kelak:**
  - **Skrip:** `dev/mv_ablation.py` (ukur Multi-Sudut per bagian), `dev/hair_label_sheet.py` dan `dev/hair_label_rubric.md` (pelabelan), `dev/hair_reader_eval.py` (pembanding, fitur, paritas, probe), dan `dev/hair_labels_design.csv` (label 60 foto dari pengguna).
  - **Data di `G:\Penyimpanan\Okarin_TahapC`:** `mv/` berisi build dan log 1.0. `label/` berisi CSV label, lembar gambar, cache pembaca, dan fitur.
  - **`Stok Baru` (34 foto, root proyek, tidak di-commit):** belum pernah dibuka Claude dan belum diberi label. Masih layak dipakai sebagai **data uji segar**. Nomor 93 ("Zanaga") perlu dicek pengguna, karena namanya mirip Edoardo Zanaga di foto lama.

### Yang terbawa ke Tahap D (belum dikerjakan)
1. **Paritas pembaca ikal antara exe rilis dan versi pengembangan.** DINOv2 INT8 (`hairmatch.photo_curly`, `peshair` DINOv2) dihitung berbeda oleh onnxruntime 1.24.4 (`.venv`) dan 1.32.0 (`.venv-build`). Keputusan ikal berubah di 1–2 dari 55 foto. Perbaikan yang mungkin:
   - samakan onnxruntime di build rilis (selaras dengan butir `onnxruntime-directml` di Tahap D);
   - atau pakai DINOv2 FP32, yang paritasnya terbukti 1,000000 tetapi menambah sekitar 88 MB.

   Setelah diganti, cek ulang hasil di beberapa foto.
2. **Bug "Jenis rambut":** pilihan manual di GUI mengubah `hairmatch.HAIR_TYPE`, tetapi `hairsculpt.pick_best_topology` tidak membacanya. Jadi pilihan itu tidak berpengaruh di AI Hybrid 3D.
3. **Telinga base (pengganti Target 3):** menyamakan warna telinga base dan membersihkan noda telinga (misalnya telinga kanan Witan), tanpa foto samping.

---

## Detail Tahap D — Keputusan dan Sub-tugas (mulai 2026-12-04)

**Ringkasan posisi untuk dibawa ke AI lain (2026-12-07):** `CATATAN_PROGRES_TAHAP_D.md`.

**Asal rencana:** `planner` membuat draf, dan temuannya dicek Claude ke kode. Bagian besar dikritik Gemini lewat `agy --mode=plan` (2 dari 2 panggilan). Draf dan proyek tidak berubah setelah panggilan itu.

**Keputusan pengguna (2026-12-04):**
1. Bagian besar dikritik Gemini lewat `agy`.
2. Tugas kecil yang tidak mengubah hasil wajah **dikerjakan langsung**.
3. Bug "Jenis rambut" **dan** "Panjang" **diperbaiki**. Ini mengubah pemilihan Mode 2 **hanya** saat jenis atau panjang dipilih manual; mode Otomatis tetap sama persis.
4. Nilai Penuaan yang terbawa ke Batch adalah **bug**, dan disamakan dengan generate tunggal (kembali ke 0).

**Temuan planner yang sudah dicek ke kode:**
- **Efek uban sudah ada** sebagai slider "Uban / abu-abu" untuk lima bagian (`texproj.PARTS`: rambut, kulit kepala, alis, jenggot cat, jenggot 3D). Uban v2 cukup berupa pengatur cepat untuk slider itu.
- **Bug "Jenis rambut/Panjang":** `hairsculpt.pick_best_topology` tidak membaca `hairmatch.HAIR_TYPE` / `HAIR_LEN`. Pilihan lama juga disimpan di `st['optb_pick']`, dan hanya dihitung ulang kalau `optb_force` berubah.
- **Paritas INT8 lebih luas dari keputusan ikal.** Vektor DINOv2 INT8 yang sama juga dipakai untuk mencari donor (`bank['dino'] @ dino_q`) dan tie-break base (`library._dino_face_batch`). Karena INT8 dan FP32 hanya bercosinus 0,91, beralih ke FP32 **bukan** perbaikan sederhana: bank, probe, input HairNet, dan cache harus dibangun ulang.
- **`build_release.py` mencari lisensi dengan nama distribusi `onnxruntime`.** Kalau yang terpasang `onnxruntime-directml`, lisensinya terlewat tanpa pesan.
- **Proyek tidak menyimpan `prehair_<id>.pkl`**, dan mirror di Tab 03 juga mensyaratkan file itu (`gui._mirror_hair_now`).
- **Batch tidak mengembalikan `aging` ke 0** (`batch._batch_tex_opts`), padahal `generate_auto` di jendela utama melakukannya.
- **`lang.EN` punya 52 kunci ganda**, bukan 23: 41 dengan nilai sama, 11 dengan nilai berbeda.
- `pip` tidak ada di `.venv` dan `.venv-build`. Drive I: hanya tersisa sekitar 2 GB, padahal `build_release.py` menulis `_build\` dan `released\` di I:.

### Status sub-tugas Tahap D
| Sub-tugas | Ukuran | Status | Commit | Catatan |
|---|---|---|---|---|
| **D1** Kunci ganda `lang.py` | kecil | **SELESAI** | `ac4aa92` | 54 salinan lama dari 52 kunci dihapus. Yang dipertahankan selalu salinan **terakhir**, karena itulah yang dipakai Python, jadi `lang.EN` **sama persis** (1.181 kunci). Uji mandiri `lang.py` kini menolak kunci ganda |
| **D2** Bug "Jenis rambut" + "Panjang" | kecil (disetujui) | **SELESAI** | `8cc5e88` | Pilihan manual kini menimpa bacaan foto di `pick_best_topology`. Pilihan AI yang tersimpan dihitung ulang saat jenis atau panjang berubah (Mode 2, juga bahan Mode 1). GUI kini mengirim "Panjang" ke generate, ganti rambut, rakit, dan mirror; sebelumnya hanya ke peringkat. **Mode Otomatis sama persis** dengan HEAD pada 6 foto uji: pid, mirror, skor, flag, dan 60 peringkat teratas. Uji ujung-ke-ujung: generate memilih 1741; ganti rambut dengan "Keriting + Panjang" memilih 157724; kembali ke Otomatis memilih 1741 lagi dengan skor sama |
| **D3** Thumbnail di daftar Penyimpanan | kecil | **SELESAI** | `7b14eb5` | Ikon 40 px dari `mini_<id>.png` (render 180 px dari `portrait.py`) di tab Proyek dan Work. Ikon disimpan per (file, waktu ubah), jadi mengetik di kotak cari tidak membaca ulang gambar. Tanpa import berat |
| **D5a** Pilih Non-Rakit/Rakit di Inspektur Batch + reset Penuaan di Batch | kecil | **SELESAI** | `dbf3400` | Dua tombol muncul di Inspektur bila baris dibangun dua versi (`variants_<id>.json`). Klik menukar versi di folder kerja baris itu (`gui._switch_work_variant`), lalu merender ulang preview dan miniface, karena export membaca miniface. Tombol menolak bila batch atau jendela utama sedang berjalan. Penuaan Tab 03 tidak lagi terbawa ke batch: `_batch_tex_opts` mengembalikannya ke 0, sama seperti generate tunggal |
| **D4** Preset usia + pengatur Uban (hanya GUI) | kecil | BELUM | — | Nilainya perlu dinilai pengguna di game |
| **D5b** Tombol Mirror di Inspektur Batch | besar | **SELESAI (kode + uji)**, menunggu penilaian 1 wajah di game | `d4d09a2` | Opsi (i). Tombol "↔ Mirror Rambut" di Inspektur. Aktif hanya untuk wajah buatan batch yang belum disentuh. Lihat "Hasil D5b" di bawah |
| D5b-perapian: Mirror memberi lagi perapian rambut "Kualitas tinggi" | kecil (disetujui: "Ya, perbaiki") | **SELESAI** | `cd5a3fb` | Berlaku untuk Mirror Tab 03 dan Batch. Lihat "Perbaikan perapian Mirror" di bawah |
| **D6a** Paritas exe dengan dev (onnxruntime CPU 1.24.4) | besar | **SELESAI** — `.venv-build` kini memakai onnxruntime 1.24.4 | berhenti `8648641`, selesai `56362b8` | Pengguna mengganti batas ZIP menjadi ≤ 438,5 MB, yaitu build HEAD tanpa D6a ditambah 10 MB. Build ulang lulus semua gerbang: ZIP 424,3 MB, DLL bersih, dan exe sama dengan dev di 5 foto. Build rilis final tetap di akhir Tahap D. Lihat "Hasil D6a" di bawah |
| D6a-lisensi: `packaging/build_release.py` | bagian D6a | **SELESAI** | `248ecef` | Build berhenti dengan pesan bila paket yang dibundel tidak terpasang, termasuk onnxruntime dengan nama lain (`onnxruntime-directml` diterima), atau bila paket tidak punya file lisensi. Pengecualian: `flatbuffers`, yang lisensinya sudah tercatat di THIRD_PARTY_NOTICES. Sudah diuji di folder sementara. Build D6a (2026-12-07) membawa lisensi onnxruntime 1.24.4 |
| **D7** Sports tape v2 (lengan saja) | besar | **Tape tetap seperti sekarang** (keputusan pengguna 2026-12-07). Rencana 2D v2 di bawah belum dikoding; tanya pengguna dulu. Riset tape 3D: jalur folder wajah **tertutup** | — | Paha dikeluarkan. Lihat "Riset tape 3D" di bawah |
| **D8** Pembersihan telinga base | besar | **SELESAI (kode + uji)**. Witan dinilai di game: "Noda hilang, rapi". Menunggu 2 wajah lain | `aa764ad` | Kotak centang "Bersihkan noda telinga base" di Tab 03, nilai awal mati. Semua ambang terkunci lolos. Lihat "Hasil D8" di bawah |
| **D9** Penuaan per zona | besar | ditunda | — | Menunggu penilaian preset usia |

### Rencana akhir bagian besar Tahap D (2026-12-04) — DISETUJUI PENGGUNA ("Setuju, mulai D6a")
**Asal:** draf `planner` dan 5 kritik Gemini. Kelima kritik diterima setelah dicek ke kode. Gemini sudah dipanggil 2 dari 2 kali untuk tugas ini, jadi tidak ada panggilan lagi. Satu fakta dicek langsung: wheel onnxruntime CPU 1.24.4 untuk Python 3.14 Windows (`cp314-win_amd64`) **tersedia** di PyPI. Wheel itu hanya dicek, belum diunduh.

**Urutan pengerjaan:**
1. D6a
2. D5b
3. D7, setelah pengguna memastikan tape lengan muncul di game
4. D8

D6b dan D9 ditunda. Satu commit per sub-tugas.

**D6a. Paritas exe dengan dev, memakai onnxruntime CPU 1.24.4 di `.venv-build` tanpa DirectML** (kritik 1–4)
1. **Pembanding sebelum ada perubahan.** Diukur di `.venv` dan `.venv-build` pada 55 foto desain (Stok Baru tidak dipakai):
   - vektor DINOv2 INT8;
   - `photo_curly`;
   - pilihan Mode 2: pid, mirror, dan flag;
   - base terpilih dan 3 base teratas;
   - keluaran model FP32 (faceparse, depth, HairNet) pada 5 foto.
2. **Cadangan dan pemasangan.**
   - Daftar paket `.venv-build` dan wheel 1.32.0 disimpan di G:.
   - Wheel `onnxruntime-1.24.4-cp314-cp314-win_amd64.whl` diunduh dari PyPI dan dipasang dengan `uv`. **Izin unduh dan pasang diminta dulu ke pengguna.**
3. **Pengukuran ulang.** Langkah 1 diulang. Syarat lulus dikunci sekarang:
   - cosinus DINOv2 ≥ 0,9999 di setiap foto;
   - pada 55/55 foto, hasil berikut sama: keputusan ikal, pid/mirror/flag Mode 2, base terpilih, dan 3 base teratas;
   - keluaran FP32 berbeda paling banyak 1e-4 dari `.venv`.

   Kalau satu syarat saja gagal, 1.32.0 dipasang kembali, pekerjaan dihentikan, dan hasilnya dilaporkan.

   **Rincian yang ditetapkan sebelum pengukuran pertama (2026-12-04):**
   - **Pembanding** adalah `.venv` yang dijalankan di CPU (`OKARIN_GPU=cpu`). Exe tidak memakai DirectML, jadi penyedia eksekusinya harus sama; yang diuji hanya versi onnxruntime. Hasil dev di DirectML dilaporkan, tetapi **tidak menjadi gerbang**.
   - **"Beda 1e-4" pada keluaran FP32** dihitung sebagai `max |a − b| / max |a|`, yaitu relatif terhadap skala keluaran model itu sendiri.
   - **Cosinus** dihitung untuk ketiga vektor DINOv2: pencarian donor, probe ikal, dan tie-break base.
   - **"Keputusan ikal"** memakai kelas aturan C0 (G/I/L).
   - **Foto yang gagal dibaca** harus gagal di kedua lingkungan.
   - Alat ukurnya `dev/ort_parity.py`.
4. **Tes standar** di kedua venv.
5. **Build uji**, ditulis ke G: dan bukan ke I:. Gerbang yang harus lolos:
   - ZIP ≤ 391 MB, yaitu 381,3 MB ditambah 10 MB;
     **diganti pengguna (2026-12-04, "Ya, ganti batasnya"), sebelum build ulang: ZIP ≤ 438,5 MB**, yaitu build HEAD tanpa D6a (428,5 MB) ditambah 10 MB. Dasar 381,3 MB dari v1.1.0 belum memuat model faceparse dari Tahap A/B;
   - DLL di `_internal\onnxruntime\capi` dicatat, dan versinya 1.24.4;
   - exe berjalan dari salinan di G: dengan PATH yang tidak berisi Python atau `.venv`;
   - 5 foto dibuat lewat exe, dan pilihan rambut serta base di log sama dengan dev.

   Kalau satu gerbang gagal, 1.32.0 dipasang kembali.
6. **Build rilis final** dibuat sekali di akhir Tahap D. Hasilnya diukur dan disetujui pengguna sebelum diunggah.

Selain itu, `build_release.py` diubah agar mencari lisensi dengan nama distribusi yang benar-benar terpasang. Kalau lisensinya tidak ketemu, build berhenti dengan error, bukan diam.

**Akibat yang disengaja:** exe akan memilih rambut dan ikal seperti dev. Di 1–2 dari 55 foto pilihannya berubah, dan ini dicatat di CHANGELOG.

**Hasil D6a (2026-12-04)**

Semua data ada di `G:\Penyimpanan\Okarin_TahapD\`.

- **Selisih sebelum perbaikan** (1.32.0 dibanding dev CPU, 55 foto desain):
  - cosinus DINOv2 terendah 0,9914 (pencarian donor 0,9924; probe ikal 0,9914; tie-break base 0,9954);
  - **pilihan rambut Mode 2 berbeda di 8 foto** (no 6, 7, 8, 19, 43, 45, 48, 53);
  - 3 base teratas berbeda di 2 foto;
  - keluaran HairNet bergeser sampai 0,32 relatif, karena vektor DINOv2 juga menjadi masukannya. Selisih ini lebih besar dari temuan Tahap C.
- **Langkah 3, paritas dengan 1.24.4: LULUS dan identik.**
  - Cosinus 1,000000 di ketiga vektor.
  - 0 foto berbeda: kelas ikal, pilihan rambut, base, 3 base teratas, dan error.
  - Keluaran FP32 berbeda 0.
  - Info di luar gerbang: dev di DirectML juga sama di 55/55 foto, dengan beda FP32 paling besar 6,7e-5.
- **Langkah 4, tes standar: LULUS** di kedua venv, termasuk dengan `OKARIN_GPU=cpu`.
- **Langkah 5, gerbang build uji:**

  | Gerbang | Hasil |
  |---|---|
  | ZIP ≤ 391 MB | **GAGAL**: 426,7 MB |
  | DLL onnxruntime | **LULUS**: 3 file, versi 1.24.4, tanpa DirectML |
  | Lisensi onnxruntime ikut terbawa | **LULUS** |
  | Exe jalan dengan PATH tanpa Python/.venv | **LULUS** |
  | 5 foto lewat exe (no 6, 7, 8, 19, 43, dipilih sebelum build) | **LULUS**: pilihan rambut, skor, flag, dan 5 base kandidat sama persis dengan dev, semua di CPU |

- **Mengapa gerbang ukuran gagal:**
  - Batas 391 MB dihitung dari ZIP v1.1.0. Sesudah v1.1.0, model `faceparse/resnet18.onnx` (+53 MB) masuk di Tahap A/B.
  - **Build HEAD tanpa D6a** (1.32.0, dari PowerShell) sudah berukuran **428,5 MB**.
  - Build uji D6a 426,7 MB, padahal masih membawa DLL OpenSSL milik Git (+5,8 MB, lihat di bawah). onnxruntime 1.24.4 sendiri 13 MB lebih kecil dari 1.32.0.
- **Tindakan:** sesuai aturan yang dikunci, `.venv-build` dikembalikan ke 1.32.0 dari cadangan. Daftar paketnya identik dengan sebelum pemasangan. Batas ukuran **tidak diubah sendiri**; keputusannya di tangan pengguna.
- **Temuan kemasan, sudah diperbaiki:**
  - Build yang dijalankan dari Git Bash membawa `libssl-3-x64.dll` dan `libcrypto-3-x64.dll` milik Git. Penyebabnya hook Qt di PyInstaller yang mengambil OpenSSL apa saja yang ada di PATH.
  - `build_release.py` kini membuang folder Git dari PATH sebelum menjalankan PyInstaller, dan berhenti kalau DLL seperti itu tetap ikut terbundel.
  - Diuji dengan build dari Git Bash: DLL itu tidak lagi ikut, dan ZIP-nya sama dengan build dari PowerShell (beda sekitar 1 KB).
- **Review `code-reviewer`:** semua temuan dicek ke kode, terbukti benar, dan diperbaiki.
  - `ort_parity.py`:
    - Keluaran FP32 yang berisi NaN dulu bisa lolos sebagai PASS. Kini gagal.
    - Pesan error kedua run kini harus sama.
    - Kedua run wajib menyimpan keluaran FP32 dengan kunci yang sama, 4 × 5.
    - Run DirectML kini ditandai, karena syaratnya membandingkan CPU dengan CPU.
  - `build_release.py`:
    - Folder tujuan relatif kini di-resolve dulu.
    - Folder PATH dibuang berdasarkan isinya (ada `libssl-3-x64.dll` / `libcrypto-3-x64.dll`), bukan berdasarkan nama.
    - Pemeriksaan akhir kini menelusuri semua subfolder dan memakai `sys.exit`, bukan `assert`.
  - Semua perbandingan dijalankan ulang pada data yang sama, dan vonisnya tidak berubah. Kasus buatan dengan NaN dan dengan error berbeda kini gagal seperti seharusnya.
- **Keputusan pengguna (2026-12-04): "Ya, ganti batasnya."**
  - Batas baru: ZIP ≤ 438,5 MB, yaitu build HEAD tanpa D6a (428,5 MB) ditambah 10 MB.
  - Batas ini dicatat di langkah 5 sebelum build ulang dijalankan.
- **Build ulang dengan 1.24.4 (2026-12-07): LULUS.**
  - 1.24.4 dipasang lagi dari wheel yang sama; hash SHA-256-nya sama dengan yang dicek waktu diunduh.
  - Daftar paket `.venv-build` hanya berbeda di onnxruntime dibanding cadangan.
  - Build dari PowerShell, ditulis ke `G:\Penyimpanan\Okarin_TahapD\build_d6a`.

  | Gerbang | Hasil |
  |---|---|
  | ZIP ≤ 438,5 MB | **LULUS**: 424,3 MB (444.938.273 byte), 4,2 MB lebih kecil dari build HEAD tanpa D6a |
  | DLL onnxruntime | **LULUS**: `onnxruntime.dll` dan `onnxruntime_providers_shared.dll` versi 1.24; dist-info 1.24.4; tanpa DirectML; tanpa DLL OpenSSL milik Git |
  | Lisensi onnxruntime ikut terbawa | **LULUS**: `LICENSE` dan `ThirdPartyNotices.txt` |
  | Exe jalan dengan PATH tanpa Python/.venv | **LULUS** |
  | 5 foto lewat exe (no 6, 7, 8, 19, 43) | **LULUS**: pilihan rambut, skor, flag, dan 5 base kandidat sama persis dengan dev; kelima model memakai CPU |

  - Tes standar dengan `.venv-build` 1.24.4: lulus (`.venv` test_rakit; `.venv-build` 7 tes termasuk smoke_gui; smoke global "28 ok").
  - **Akibat yang disengaja:** dibanding exe v1.1.0, pilihan rambut Mode 2 dari exe berikutnya berubah di 8 dari 55 foto desain, dan menjadi sama dengan dev.

**D6b. DirectML di exe: DITUNDA** (kritik 1)
- Crash native di driver GPU tidak bisa ditangkap oleh fallback `ai_device`, dan perlu diuji di beberapa GPU.
- Kalau nanti dibuka, CPU tetap menjadi bawaan dan DirectML menjadi pilihan di Tab 07.

**D5b. Mirror di Inspektur Batch, opsi (i)** (kritik 5)
- **Alasan:** Tab 03 juga mensyaratkan `WORK\prehair_<id>.pkl` (`gui._mirror_hair_now`), jadi opsi (ii) hanya memindahkan masalah.
- **Kapan tombol aktif:** hanya kalau `WORK\prehair_<id>.pkl` ada **dan** `face.fpk` di WORK sama byte-nya dengan `face.fpk` di proyek baris itu. Batch membuat wajah di WORK lalu menyimpannya ke proyek, jadi syarat ini terpenuhi tepat setelah batch selesai.
- **Alurnya:**
  1. Mirror dijalankan di WORK (`fit.py mirror`, alur yang sama dengan Tab 03).
  2. File kerja wajah itu disalin ulang ke proyek.
  3. Preview dan miniface dirender ulang.
- **Kalau cache tidak ada:** tombol mati dengan keterangan "cache hilang: Ulang Baris dulu". `.pkl` tidak ditambahkan ke proyek, karena ukurannya 27–89 MB per wajah.
- **Uji:**
  - smoke: tombol mati kalau cache tidak ada atau `face.fpk` berbeda;
  - smoke: tombol aktif, mengantrekan `fit.py mirror`, lalu hasilnya disalin balik;
  - pengguna menilai 1 wajah di game.

**Hasil D5b (2026-12-07)**
- **Kode** (`batch.py`): tombol "↔ Mirror Rambut" di baris QC Inspektur, di samping Lulus QC dan Ulang Baris.
  - Tombol aktif hanya kalau ketiga syarat ini terpenuhi:
    - `WORK\prehair_<id>.pkl` ada;
    - `face.fpk` di WORK sama byte-nya dengan milik proyek;
    - `proyek.json` ditulis oleh batch (`sliders` kosong).
  - **Syarat ketiga tambahan dari rencana.** Mirror dari batch tidak membawa slider, editan tekstur, atau warna dari Studio, jadi proyek yang disimpan dari Studio akan kehilangan editannya. Untuk proyek seperti itu tombolnya mati dengan keterangan "Proyek ini disimpan dari Studio: pakai Mirror di Tab 03."
  - Kalau dua syarat pertama gagal, keterangannya "Cache hilang: Ulang Baris dulu."
  - Tombol menolak jalan bila batch atau jendela utama sedang bekerja.
  - **Urutan:** `fit.py mirror` di WORK, lalu render preview dan miniface di WORK, lalu file kerja disalin ke proyek. Render dipindah sebelum salin supaya proyek langsung mendapat preview dan miniface yang baru.
  - **Penyalinan:** lewat `work.tmp`. Folder `work` lama baru dibuang setelah salinan baru lengkap. `proyek.json`, foto, dan `.pkl` tidak disentuh.
  - **Penyesuaian D5a:** pilihan Non-Rakit/Rakit kini juga diterapkan ke salinan WORK, bila WORK masih sama dengan proyek. Dengan begitu Mirror membalik varian yang dipilih pengguna.
- **Uji smoke** (`dev/smoke_gui.py`). Tombol mati bila:
  - cache tidak ada;
  - face di WORK berbeda;
  - proyek disimpan dari Studio.

  Tombol aktif mengantrekan `fit.py mirror ... toggle` dan render preview. Hasilnya disalin balik tanpa `.pkl`, tanpa sisa `work.tmp` atau `work.old`, dan dengan `proyek.json` serta foto utuh. Ganti varian juga menjaga WORK tetap sama dengan proyek.
- **Uji ujung-ke-ujung** di G: dengan foto desain `250193220.jpg`, dibuat seperti batch (`hair_gen` 2, Dual-Mode, varian aktif Rakit `1750_M`):
  - `fit.py mirror` tanpa `--tex` berjalan dan mengubah face.fpk;
  - rambut 1750 dibalik ke arah asli (`HAIR_MIRROR_STATE 0`) lalu kembali ke mirror (`1`).
- **Tes standar: LULUS** (`.venv` test_rakit; `.venv-build` 1.24.4 dengan 7 tes termasuk smoke_gui; smoke global "28 ok").
- **Review `code-reviewer`:** dua temuan, keduanya dicek ke kode dan **tidak terbukti**, jadi kode tidak diubah.
  - "Jendela utama macet sibuk tanpa pesan bila penyalinan gagal": penangkap error global (`gui.py:5655-5672`) sudah mengosongkan antrean, mematikan status sibuk, dan menampilkan dialog error.
  - "`work.old` bisa terhapus setelah crash": tidak bisa terjadi lewat UI. Tanpa folder `work`, syarat face sama gagal, jadi Mirror terkunci.
- **Temuan lama, bukan dari D5b (diperbaiki di D5b-perapian, lihat di bawah):**
  - Mirror membangun ulang rambut lewat `finish_hair`, tanpa langkah perapian yang dijalankan build "Kualitas tinggi" sesudahnya: `rakit.tuck_ears` dan `rakit.shape_to_photo`.
  - Contohnya, uji di atas mencatat "rakit volume: height x0.60" dan "rakit tails x1.15". Setelah dua kali Mirror, face.fpk tidak kembali sama dengan build awal.
  - Tombol Mirror Tab 03 memakai fungsi yang sama (`mirror_current_hair`), jadi terkena hal yang sama.

**Perbaikan perapian Mirror (2026-12-07, disetujui pengguna: "Ya, perbaiki")**
- **Masalah:** build "Kualitas tinggi" (`finish_hair_best`) memberi rambut dua hal yang hilang saat Mirror (`mirror_current_hair`), baik di Tab 03 maupun di Batch:
  - **fade dari foto samping:** pada foto multi-sudut, bila fade otomatis;
  - **perapian terakhir:** `rakit.tuck_ears` dan `rakit.shape_to_photo` (volume, ekor, poni).
- **Perbaikan** (`fit.py`):
  - Perapian terakhir dipindah ke `_hq_polish`. Build memakainya dengan masukan yang sama seperti sebelumnya.
  - Build mencatat yang sudah diberikannya di `st['hq_polish']`: level fade samping dan apakah telinga dirapikan. Catatan ini ikut tersimpan di `prehair_<id>.pkl`.
  - Catatan dibuang di awal setiap build "Kualitas tinggi" (termasuk yang berhenti lebih awal: bukan mode tinggi, botak, atau donor manual) dan oleh Rakit Manual Tab 02.
  - Mirror memakai fade yang tercatat, kecuali pengguna sudah memilih fade sendiri. Mirror juga menjalankan `_hq_polish` setelah membangun ulang, kecuali varian aktifnya Non-Rakit, karena snapshot Non-Rakit diambil sebelum perapian.
  - `prehair_<id>.pkl` lama tidak punya catatan ini, jadi Mirror pada wajah lama berjalan seperti dulu sampai wajah itu di-generate ulang.
- **Uji:**
  - **Unit** (`dev/test_rakit.py`), dengan `finish_hair` dan `_hq_polish` palsu, 5 kasus:
    - fade tercatat dipakai;
    - fade pilihan pengguna menang;
    - Non-Rakit tanpa perapian;
    - catatan tanpa fade tetap dirapikan;
    - tanpa catatan, tanpa perapian.
  - **Ujung-ke-ujung** di G: (foto `250193220.jpg`, Dual-Mode, varian Rakit `1750_M`):
    - build baru **sama byte-nya** dengan build sebelum perbaikan;
    - kedua Mirror kini menjalankan perapian: "rakit tails x1.16" dan "x1.15" dipertahankan, volume dicoba lalu dibatalkan karena siluet memburuk.
  - **Tes standar: LULUS** (`.venv` test_rakit; `.venv-build` 1.24.4 dengan 7 tes; smoke global "28 ok").
  - **Catatan:** dua kali Mirror tetap tidak kembali sama byte-nya dengan build awal. Mirror membangun ulang donor dengan cara lain dari pembuat kandidat "Kualitas tinggi" (`crown=False`, `sweep=False`), sehingga siluet sebelum perapian sudah berbeda: 0,642 dibanding 0,595. Siluet akhirnya 0,648, dibanding 0,627 pada build awal. Ini sifat lama Mirror dan tidak diubah.
- **Review `code-reviewer`:** tidak ada bug nyata. Diperiksa:
  - semua jalur pembangun rambut, dan tidak ada catatan yang basi;
  - semua kasus varian aktif;
  - rapikan-telinga ganda pada rambut rakitan, yang terbukti tidak berbahaya;
  - kesamaan masukan perapian.

  Catatan kecilnya, perapian memakai slider dari pickle dan bukan dari GUI. Ini sama dengan perilaku build sebelumnya, jadi tidak diubah.

**D7. Sports tape v2, lengan saja** (kritik 4)
- **Prasyarat:** pengguna memastikan tape lengan muncul di game. Paha dikeluarkan, karena Garuda mengabaikan tekstur paha per pemain (sudah diuji).
- **Isi:**
  - `offset` dalam mm, dengan nilai awal 0, di `_arm_masks` dan `render_layer`;
  - preset 'sleeve' dan 'elbow';
  - slider offset di Tab 04.
- **Bukti:** pada offset 0, hash setiap preset × sisi (512 px) sama sebelum dan sesudah perubahan.
- **Dibuang:** normal map dan roughness kain.

**Riset tape 3D (2026-12-07): jalur folder wajah TERTUTUP.** Tidak ada kode aplikasi yang berubah.
- **Pertanyaan pengguna:** bisakah tape dibuat 3D seperti mod PRDX (SP Football Life 2027)?
- **PRDX** terenkripsi (`.enc`), dimuat `PES21_Hook.dll` miliknya dengan lisensi, dan berbayar. File-nya tidak dibuka dan tidak boleh dipakai.
- **Ide yang diuji:** mesh tape dari kulit `arm.fmdl` digabung ke `face_high.fmdl` (`fmdl.append_meshes`) dan diikat ke tulang lengan menurut nama.
  - **Uji 1, Dewangga 156317:** tape tergambar putih bersih, tetapi melayang ±40 cm di atas kepala.
  - **Uji 2, 5 kubus**, masing-masing 100% pada satu tulang:
    - `sk_head` dan `sk_chest` tepat di posisi rancangan;
    - `sk_upperarm_l`, `sk_forearm_l`, dan `sk_hand_l` di atas kepala, ±1 m di belakang pemain, terputar sebagai satu blok.
- **Kesimpulan:** model folder wajah tidak mendapat gerakan tulang lengan.
- **Keputusan pengguna:** tape tetap seperti sekarang, dan 3D hanya dicatat untuk nanti.
- **Pilihan untuk nanti (belum diuji):**
  - Wrist Taping bawaan game, dinyalakan pengguna di Strip Style;
  - slot model sarung tangan yang isinya hanya tape.
- **Rincian, data, dan skrip:** `CATATAN_PROGRES_TAHAP_D.md` bagian 4, dan `G:\Penyimpanan\Okarin_TahapD\d7_spike\`.

**D8. Pembersihan telinga base: `ear_clean`, nilai awal 0** (kritik 4)

Ambang di bawah dikunci sekarang:
- Saat mati, tekstur sama byte dengan sebelumnya.
- Di luar area UV telinga, tekstur juga sama byte, termasuk saat opsi menyala.
- **Noda buatan** (bulatan 6 px, ΔL* ≥ 20 dari sekitarnya) di area telinga: kontras yang tersisa ≤ 30%.
- **Lipatan telinga:** kontras lipatan terhadap rata-rata telinga tetap 85–115% dari aslinya.
- **Tepi area telinga:** beda L* rata-rata di cincin 4 px di luar batas ≤ 1,0.

Setelah ambang lolos, pengguna menilai Witan dan 2 wajah lain di game. Pekerjaan berhenti kalau 2 putaran tidak memberi perbaikan yang terlihat, atau kalau lipatan telinga hilang.

**Rincian D8 yang ditetapkan sebelum pengukuran pertama (2026-12-07):**
- **Temuan awal**, dari melihat saja dan tanpa mengukur: noda Witan (base 125037) adalah bercak gelap keunguan **di bawah cuping** telinga sisi x positif. Bercak itu ada di tekstur base asli, dan harmonisasi hanya melunakkannya. Letaknya tepat di luar segitiga daun telinga.
- **Area UV telinga:** segitiga daun telinga template (`models/ear_shape.npz`, titik `n_ear` / `p_ear`), diperlebar 16 px pada tekstur 1024 (dihitung relatif terhadap ukuran tekstur) supaya pangkal cuping ikut. Texel rambut (alpha tekstur) dikeluarkan. Base yang bukan template tidak mendapat area, jadi opsinya tidak berpengaruh.
- **Wajah uji:** Witan (156324), Rumakiek (31752), dan foto desain `250193220.jpg` (99201, build di G:). Semua dibaca dari `texraw_<id>.png`, dan folder proyek hanya dibaca. Ukuran dihitung di L* CIELAB (0–100).
- **Noda buatan:**
  - bulatan berdiameter 6 px yang dibuat lebih gelap ΔL* = −20 dari rata-rata sekitarnya, a*/b* tetap;
  - diletakkan di titik grid berjarak 14 px di dalam area yang diperkecil 4 px, pada kulit polos: tidak ada piksel lipatan dalam kotak 9×9;
  - **kontras tersisa** = (L* cincin 3–5 px di sekeliling − L* bulatan) sesudah dibersihkan, dibagi nilai yang sama sebelum dibersihkan;
  - syaratnya ≤ 30% di **setiap** bulatan.
- **Lipatan:**
  - piksel area yang |L* − median 15 px| ≥ 3 pada tekstur tanpa noda buatan;
  - kontras = rata-rata |L* − rata-rata L* area| di piksel lipatan;
  - sesudah/sebelum harus 85–115% di setiap telinga.
- **Tepi:** bagian luar area wajib sama byte (ambang ke-2), jadi cincin luar pasti berselisih 0. Karena itu ambang tepi dibaca sebagai "tidak ada tangga baru": |rata-rata L* sesudah − sebelum| di cincin 4 px **di dalam** batas ≤ 1,0, di setiap telinga. Cincin luar tetap dilaporkan.

**Hasil D8 (2026-12-07)**
- **Cara kerja** (`texproj.clean_ears`, dipanggil paling awal di `texproj.adjust` bila `ear_clean` = 1):
  - Area: segitiga daun telinga (`texproj.ear_mask`, 256 px, disimpan di fitcache sebagai `ears`) diperlebar 16 px, rambut menurut alpha dikeluarkan. Build lama tanpa `ears` mengambilnya dari base lewat `base_dir`.
  - Di tiap area, kantong gelap L* dinaikkan tingkat demi tingkat sampai meluap (*area closing*). Kantong berhenti naik bila:
    - sudah 300 texel;
    - menyentuh tepi area;
    - bentuknya tidak bulat: texel < 0,6 × 2π × sebaran, dinilai mulai 50 texel. Ini lipatan, lurus atau melengkung.
  - Kantong yang lebih dangkal dari 4 L* dianggap pori kulit dan tidak diisi.
  - Texel yang diisi dilukis dari kulit sekitarnya (`cv2.inpaint`). L*-nya minimal tingkat luapan, atau tepat setinggi lipatan bila kantong itu meluap ke lipatan.
  - Texel lain sama byte.
- **Tambahan di luar rincian terkunci: gerbang rambut lukis.**
  - Di 99201, rambut panjang donor dilukis menutupi kedua telinga, dan alpha di sana 0. Akibatnya aturan "rambut menurut alpha" tidak mengeluarkannya.
  - Area yang lebih dari 75% berupa rambut menurut warna kini dilewati utuh. Angkanya: 99201 96–98%, Witan 2%, Rumakiek 36–45%.
  - Karena itu uji noda buatan di 99201 tidak berlaku: bulatannya jatuh di atas helai rambut. Sebagai pengganti, diukur juga tekstur asli base 99201 (178102), yang telinganya terlihat.
- **Hasil ukur** (ambang terkunci; "kiri / kanan" = sisi UV x < ½ / x > ½):

| Tekstur | Texel diubah | Noda buatan: sisa kontras maks (rata-rata) | Lipatan kiri / kanan | Tepi dalam kiri / kanan |
|---|---|---|---|---|
| Witan 156324 | 458 | 22,2% (0,6%) dari 58 | 98,9% / 97,1% | 0,011 / 0,011 |
| Rumakiek 31752 | 202 | 27,3% (0,3%) dari 49 | 100,2% / 100,3% | 0,003 / 0,000 |
| 99201 (texraw) | 0, dilewati gerbang rambut | tidak berlaku | 100% / 100% | 0 / 0 |
| Base 178102, tekstur asli | 277 | 15,5% (−0,4%) dari 36 | 99,3% / 97,7% | 0,000 / 0,000 |

  - Mati dan di luar area: sama byte di keempat tekstur. Cincin luar 0,000.
  - Waktu: 0,3–0,4 detik per tekstur 1024.
  - Noda Witan di bawah cuping kanan hilang tanpa tepi terlihat (dicek dengan zoom 4×).
- **Jalan menuju hasil itu** (semua diukur ulang dengan ambang yang sama):
  - *Area closing* murni mengisi potongan lipatan: lipatan Witan kanan turun ke 84,6%, gagal.
  - Saringan bentuk dengan rasio panjang/lebar masih mengisi lipatan heliks berbentuk sabit di 178102, sehingga tersisa garis tepi gelap. Diganti dengan ukuran kepadatan, yang juga menangkap lengkungan.
  - Beberapa texel pertama sebuah noda bisa berbentuk apa saja dan sempat terkunci sebagai "lipatan". Karena itu bentuk baru dinilai mulai 50 texel.
  - Isian setinggi tingkat luapan menyisakan 31–34% pada 3 noda Rumakiek. Isian rata-rata Gaussian meninggalkan bercak bertepi pada noda Witan. Akhirnya dipakai `cv2.inpaint`, dengan tingkat lipatan untuk kantong yang meluap ke lipatan.
- **Sambungan:**
  - Tab 03 punya kotak centang di grup "Warna kulit (Live)", dengan teks EN.
  - Pratinjau 3D live: `viewport._live_skin` menjalankan pembersihan lalu penuaan.
  - Tab 04 mengikuti lewat `_face_colored`.
  - Batch membawa pilihan Tab 03.
  - Ganti rambut, rakit, dan mirror ikut karena `ear_clean` masuk `POST`.
- **Uji:**
  - `dev/test_skin_tex.py` no. 12: tekstur sintetis. Noda terisi, lipatan tipis dan luar area sama byte, rambut lukis dilewati. Tes ini gagal bila perlindungan lipatan dimatikan.
  - `dev/smoke_gui.py`: kotak centang, reset, dan teks EN.
- **code-reviewer:** tidak ada temuan kritis atau tinggi. Temuan yang dicek ke kode lalu diperbaiki:
  - **sedang:** dengan opsi menyala, tiap geseran slider Penuaan menjalankan pembersihan lagi (~0,3 detik). Hasil bersih kini disimpan sekali per wajah yang dimuat; terukur 0 pengulangan selama 3 geseran.
  - **kecil:** tekstur tidak persegi akan galat. Ukurannya kini dibaca dari tinggi dan lebar.
- **Temuan reviewer yang dibiarkan:**
  - base build lama dibaca sekali per base di jendela utama, lalu disimpan;
  - normal map penuaan memakai kulit sebelum dibersihkan, dan efeknya tidak terlihat.
- **Penilaian di game (2026-12-07):** Witan dinilai pengguna "Noda hilang, rapi".
- **Belum dicek:** 2 wajah lain di game. 99201 tidak cocok sebagai wajah penilaian karena telinganya tertutup rambut.

**D9. Penuaan per zona: DITUNDA** sampai preset usia (D4) dinilai di game.

**D4 (tugas kecil yang tersisa):** preset usia dan pengatur Uban. Nilainya ditentukan pengguna.

## Pasca Tahap D: Uji Regresi v2-vault & Poin 2 Kulit Kepala (2026-12-08)

### Uji Regresi v2-vault vs Sebelum Gemini (2026-12-08) — GAGAL GERBANG SKOR, SETARA DI MATA PENGGUNA
- **Yang dibandingkan:**
  - `lama` = `fd4855f`;
  - `baru` = `e194212` dengan `OKARIN_ASSET_MODE=legacy`.
  - WIP Gemini yang belum di-commit tidak ikut diuji.
- **Cara:**
  - 10 foto `dev/testset`, ID `99901`–`99910`.
  - Perintah `fit.py auto` sama untuk kedua versi, dengan penggaris kode lama.
  - Kriteria dikunci sebelum run.
  - Dua lengan: bawaan GUI (`hair_gen=0`) dan Mode 2 Kualitas tinggi (`hair_gen=2`, `hair_rb=1`).
  - Data: `G:\Penyimpanan\Okarin_TahapD\regresi_v2vault\` (`KRITERIA.md`, `HASIL.md`).
- **Hasil:**
  - **Crash:** 0 di 40 generate.
  - **Donor:** identik di semua pasangan lengan 1. Di lengan 2, pilihan akhir auto-rakit berbeda di sedikitnya 4 dari 10 wajah (02, 03, 09, 10).
  - **Pipeline:** deterministik (run ulang memberi skor yang sama).
  - **Siluet depan (`seg_front`):**
    - Lengan 1: median −0,0014.
    - Lengan 2: median −0,0022, dan wajah 04 turun −0,035, melewati batas 0,03.
    - **Gerbang 2 gagal di kedua lengan.**
  - **Waktu:** di Mode 2, versi baru sekitar 7% lebih lambat.
- **Penilaian buta pengguna (Mode 2):** A dan B sama bagus, keduanya hanya perlu penyesuaian kecil. Gerbang 3 lolos (seri).
- **Kesimpulan sesuai aturan yang dikunci:**
  - v2-vault **tidak** dipakai sebagai dasar kerja apa adanya.
  - Perubahan rambut Gemini tidak memberi peningkatan yang terlihat, sementara skornya sedikit turun.
  - Branch tidak di-merge dan tidak dihapus.

### Poin 2: Tekstur Dasar & Bentuk Kepala di Bawah Rambut, S0 Audit Baseline (2026-12-08)
- **Rencana:**
  - Disetujui pengguna ("Setuju, mulai S0"). Kritik Gemini dilewati atas keputusan pengguna.
  - Dasar kerja `fd4855f`.
  - File rencana: `G:\Penyimpanan\Okarin_TahapD\poin2\RENCANA_POIN2.md`.
- **S0:**
  - Audit 13 foto × Mode 0/2 memakai skrip di luar repo (`G:\Penyimpanan\Okarin_TahapD\scalp_audit\`).
  - Kode aplikasi tidak diubah.
- **Hasil:**
  - Cat "hantu" (relatif terhadap build donor asli):
    - Mode 0: rata-rata 0,17%, hanya 1 dari 13 wajah >0,5%.
    - **Mode 2:** rata-rata 1,77%, maksimal 8,27%; 5 dari 12 wajah >0,5%. Terkonfirmasi visual: pita gelap di leher saat rambut donor panjang dipendekkan.
  - Rambut melayang terukur di kedua mode, tetapi tercampur pengangkatan sengaja dari slider rambut, jadi definisinya harus dipisah dulu.
- **Keputusan pengguna (2026-12-08): "Ya, perbaiki Mode 2".**
  - Perbaikan hantu Mode 2 berupa tahap baru di `fit.py` setelah sculpt, di balik opsi tex `scalp_match` dengan bawaan 0.
  - `hairsculpt.py` dan `beard.py` tidak disentuh.
- **Branch kerja:** `poin2-kulit-kepala` dari `fd4855f`.
- **WIP Gemini yang belum di-commit** di v2-vault disimpan di `git stash` ("WIP Gemini v2-vault ..."), tidak dibuang.
- **Definisi G1 diperketat sebelum perbaikan ("jejak kartu"):** kartu digambar padat di mana alfanya > 16, lalu didilatasi 7×7. Baseline baru Mode 2: rata-rata 0,92%, maks 8,71%; wajah > 0,5% = 01, 03, 09. Mode 0: rata-rata 0,28%, wajah 09 dan 10.
- **Gerbang S5 (K1–K6) dikunci** di file rencana sebelum baris perbaikan pertama.

### Poin 2 S5 run 1: `scalp_match` untuk Mode 2 (2026-12-08) — GAGAL GERBANG, TIDAK DI-COMMIT
- **Kode (belum di-commit, cabang `poin2-kulit-kepala`):**
  - `fit.scalp_match` dan `fit.hair_cover`, di balik opsi tex `scalp_match` (bawaan 0, masuk `texproj.HAIR_GEN`).
  - Dipanggil dari `finish_hair_best` untuk rambut aktif dan varian non-rakit.
  - Cara kerja: membandingkan jejak kartu build kita dengan build Konami donornya (template UV sama). Cat donor yang dulu tertutup kartu donor, tapi kini tidak tertutup kartu kita, dihapus dari `face_bsm_alp`/`face_nrm` dan `texraw`/`nrmraw`.
  - Rambut mirror: peta donor dibalik. Base non-template dan rambut rakitan dilewati.
- **Uji:** 13 wajah Mode 2 Kualitas tinggi. Data: `G:\Penyimpanan\Okarin_TahapD\poin2\` (`HASIL_S5.json`, `lembar/`, bagian "Hasil S5 run 1" di `RENCANA_POIN2.md`).
- **Hasil per gerbang:**
  - Lolos: K1 hantu (maks 0,33%), K3 siluet depan (rata-rata −0,0001), K4 opsi mati identik per byte dengan `fd4855f`.
  - **Gagal K2:** G2 naik sampai +5,6 poin persen (09), dan juga di 03, 04, 07, 08, 13.
  - **Gagal K5:** median 9,8 detik per build, karena pass jalan dua kali.
  - Render: 09 lebih baik (pita gelap di leher hilang). 04, 07, 08, 13 lebih buruk (fade samping dan cambang terhapus, jadi garis/takik botak).
- **Temuan alat ukur:** audit S0 salah ukur untuk rambut mirror (donor tidak dibalik). G1 0,68% di wajah 01 ternyata 0%.
- **Keputusan pengguna:** "Persempit ke leher". Satu percobaan lagi dengan gerbang yang sama; kalau tetap gagal, S5 dihentikan.

### Poin 2 S5 run 2: `scalp_match` hanya di leher (2026-12-08) — GAGAL, S5 DIHENTIKAN
- **Perubahan:**
  - Hanya texel di bawah tinggi cuping telinga yang disentuh. Di run 1, semua hapusan yang merusak ada >15 mm di atas cuping.
  - Keluar cepat tanpa render bila donor tidak mengecat leher atau kartunya tidak sampai ke leher. Render dikurangi dari 9 ke 7 sudut.
- **Hasil:**
  - Hanya rambut aktif wajah 09 dan varian non-rakit wajah 10 yang berubah.
  - Lolos: K3 (Δ siluet ≈ 0), K4 (opsi mati identik per byte), K5 (median 4,1 detik).
  - **Gagal K1:** 09 sisa 1,55%, di atas cuping, sengaja tidak disentuh. **Gagal K2:** 09 +5,0 poin, karena G2 menghitung pita leher yang dihapus sebagai cat hilang.
  - Render: 09 lebih baik. Varian non-rakit 10 lebih buruk (lajur terang bertepi lurus di tengkuk).
- **Status:** S5 dihentikan sesuai aturan yang disepakati. Atas keputusan pengguna ("Ya, kembalikan"), `fit.py`/`texproj.py` dikembalikan ke `fd4855f`, jadi opsi `scalp_match` tidak ada di kode. Kodenya tersimpan sebagai patch di `G:\Penyimpanan\Okarin_TahapD\poin2\scalp_match_run2.patch` (bisa dipasang ulang dengan `git apply`).

### Poin 2: definisi ulang G3 rambut melayang (2026-12-08) — GERBANG DIKUNCI
- **Masalah G3 lama:** slider volume/top dari `fit_hair_shape` ikut terhitung melayang.
- **Definisi baru** (alat ukur di G:, kode produk tidak berubah): sisi bawah rambut per bin arah dibanding build Konami donornya. Dijepit di kulit, karena Konami menyelipkan akar kartu. Donor mirror dibalik otomatis. Tiap wajah juga diukur lantai deraunya (maks 2,8%).
- **Baseline fd4855f:**
  - Mode 0: rata-rata 3,6%, maks 18,3%. Lebih dari 3% di 02, 03, 04, 05.
  - Mode 2: rata-rata 6,4%, maks 21%.
  - Menembus ada di dalam derau.
- **Temuan:** di Mode 0, rambut melayang ada di depan dan samping, bukan di crown/belakang. Rencana S2 (kartu crown ikut `conform`) hanya mengenai sebagian kecil. Dugaannya slider `hair_sides`/`hair_fringe` yang ikut menggeser akar, tapi ini belum dibuktikan.
- **Gerbang terkunci** (pengguna: "Ya, kunci"): tiap wajah ≤3%, rata-rata ≤1,5%; menembus tidak naik >1 poin. Detail di `RENCANA_POIN2.md`.

### Poin 2: penyebab rambut melayang Mode 0 terbukti (2026-12-08)
- **Uji:** wajah 02–05 dibuild ulang (fd4855f) dengan salinan per langkah. Build akhir identik per byte dengan baseline.
- **Hasil:** G3 melonjak di langkah `conform_nape_to_base`: 02 0→10,4%, 03 3,6→18,3%, 05 1,2→6,0%. Zona kubahnya menarik kulit crown depan dan samping atas ke dalam, tapi kartu hanya ikut di belakang telinga. `fit_hair_shape` menambah +2,7 poin di 03 dan 04. Transplant sendiri sudah 3,7% di 04.
- **Arti untuk S2:** S2 (kartu ikut kulit di `conform`, Mode 0 saja) mengatasi penyebab terbesar. Tapi 03 dan 04 kemungkinan masih di atas gerbang 3%. Detail di `RENCANA_POIN2.md`.

### Poin 2 S2 run 1: kartu ikut kulit di `conform` (Mode 0) (2026-12-08) — GAGAL, KODE DIKEMBALIKAN
- **Kode:** `fit.conform_nape_to_base(..., carry_all=hg_mode == 0)`. Kartu dan shell ikut kulit di mana pun kulit bergeser. Patch di `G:\Penyimpanan\Okarin_TahapD\poin2\s2\s2_run1.patch`.
- **Lolos:** G1/G2 penjaga, G4 tengkorak sama, G6 (Mode 2 identik per byte, waktu +0 detik), G3 rata-rata 1,23%. Verifikasi standar 9/9 lolos.
- **Gagal:**
  - G3 per wajah: 03 6,8%, 04 5,3%.
  - G3 menembus: 10 +1,6 poin.
  - G5 siluet: 05 −0,040, 03 −0,027.
- **Render:** rambut 03 dan 05 lebih rendah/rata di atas, karena kartu ikut kubah tengkorak yang diturunkan `conform` sampai 16 mm.
- **Temuan alat ukur:** bingkai bin G3 ikut bergeser saat puncak tengkorak turun. Diagnostik bingkai `face_high` memberi baseline yang jauh lebih kecil (03 6,7%, bukan 18,3%). Gerbang tidak diubah.
- **Status:** atas keputusan pengguna ("Ya, kembalikan"), `fit.py` dikembalikan ke `fd4855f`. Patch tetap di G: dan masih bisa dipasang ulang.

### Poin 2: cek rambut samping melayang Ernesto Valverde (2026-12-08) — hanya diamati
- **Wajah:** `HASIL/Ernesto Valverde` (65363), build lama 29 Nov, Mode 2. Tidak ada kode yang diubah.
- **Build lama:** celah di pelipis/depan-samping (depan p90 7 mm, maks 14,8 mm; samping 7 bin >3 mm).
- **Build ulang kode sekarang (fd4855f, Mode 2 + rakit):** G3 melayang naik di `conform_nape_to_base` saja (1,3% -> 13,9%). Samping 47 bin >3 mm, jauh lebih buruk dari build lama.
- **Sebab di kode sekarang:** kubah `conform` diperluas ke puncak kepala di b187dee (2026-12-01), sesudah wajah ini dibuat.
- **Belum terbukti:** penyebab celah build lama sendiri (kodenya berbeda; kubah puncak dan `hair_rb` belum ada).
- **Status:** menunggu keputusan pengguna. Mode 2 beku: perubahan perlu izin.

## Tahap 1 urutan pengguna: tekstur dan bentuk wajah (2026-12-08)
Urutan dari pengguna: 1) tekstur dan bentuk wajah, 2) rambut + jenggot/kumis, 3) aksesoris. Rambut melayang dan cat hantu (poin 2) ada di perbatasan Tahap 1 dan 2.

- **Lebar wajah:** pas, dicek pengguna di game. Selesai.
- **Lebar leher:** tetap ditahan (keputusan pengguna).
- **Noda telinga (hanya diamati):** 14 wajah HASIL sejak 30 Nov dirender dari samping. Tekstur telinganya dipindai dengan `texproj.clean_ears` tanpa menyimpan hasil. Semuanya dibuat sebelum D8 ada (`ear_clean` mati).
  - Tidak ada noda besar.
  - Bintik gelap kecil di bawah cuping: Witan (noda base yang sudah dikenal) dan Edoardo Zanaga; Mauro Zijlstra samar. Sisanya hanya gelap alami lubang dan lipatan telinga.
  - Efek samping D8 kalau dinyalakan: di Alessandro Bonomi muncul bintik gelap di dalam cekungan telinga, dan di Nicolò Ballabio lubang telinga yang gelap alami ikut diterangkan. D8 tetap mati bawaan; centang per wajah yang bernoda.
  - Data: scratchpad sesi (`telinga/`).
- **Hidung tajam Hanif Sjahbandi (hanya diamati, kode tidak berubah):** 4 build uji di `G:\Penyimpanan\Okarin_Tahap1\hanif\` (Mode 0, model wajah FLAME x kedalaman AI). Keempatnya memilih base 104496.
  - **Penyebab:** model wajah FLAME (`face_model`, nyala bawaan) mengangkat sisi ujung hidung sampai 5,1 mm (titik 5,6 mm di samping ujung) terhadap kolumela. Kolumela tertinggal di bawah: dari depan bentuk V di bawah hidung, dari samping ujung hidung bengkok.
  - Dengan model wajah mati (kedalaman AI saja, atau keduanya mati), hidung halus dan bulat.
  - Hidung menjorok 39–44 mm di semua varian, sama dengan base asli (43,2 mm). Panjang hidung ikut base; foto depan hampir tidak mengubahnya.
  - Data: `hidung_4build.jpg`, `ukur_hidung.py`.
- **Bentuk telinga dari foto (`ear_shape`) jadi nyala bawaan?** Belum. Salah baca anting sudah diperbaiki di Tahap B (Julian, Gabriel, Teja). Pengguna sudah memakainya di 6 proyek (Daryl, Diego, Zanaga, Mauro, Ballabio, Valdeci). Aturan Tahap B masih berlaku: uji cepat 10–15 foto depan baru yang beragam sebelum nyala bawaan, dan semua foto uji lama sudah terpakai.
- **Uji hidung FLAME di 13 wajah regresi (2026-12-08, kode tidak berubah):** lengan FLAME mati dibuild baru (`--tex {"face_model": 0}`), lengan nyala memakai build Mode 0 yang sudah ada. Ukuran dan aturan dikunci sebelum hasil (`G:\Penyimpanan\Okarin_Tahap1\hidung\RENCANA_HIDUNG.md`).
  - **Angkat sisi hidung** (sisi ujung hidung terhadap kolumela, FLAME nyala − mati) ≥ 2 mm di **4 dari 13 wajah**: 08 3,3 mm, 10 2,7 mm, 11 4,9 mm, 12 3,5 mm. Hanif 5,4 mm.
  - Menurut aturan terkunci (≥ 3 wajah): masalah umum. Langkah berikutnya: rencana pengaman hidung untuk FLAME, dengan gerbang tertulis dan persetujuan pengguna.
  - Lembar A/B buta menunggu penilaian pengguna; kuncinya belum dibuka.
- **Hidung: SELESAI (penilaian pengguna).** Kunci A/B dibuka sesudah penilaian: sisi B yang dipilih pengguna adalah FLAME nyala di 10 dari 13 wajah, termasuk keempat wajah yang terangkat ≥ 2 mm. Pengaman hidung tidak dibuat dan kode tidak berubah. Untuk wajah seperti Hanif, matikan FLAME di proyeknya.
- **Berikutnya (permintaan pengguna):** tekstur wajah dari 1 foto tanpa garis batas kulit base dan kulit foto. Belum dikoding; kelayakan dan rencana dulu.
- **Audit garis batas tekstur, 13 wajah regresi (2026-12-08, kode tidak berubah):** ukuran dikunci sebelum hasil (`G:\Penyimpanan\Okarin_Tahap1\tekstur\RENCANA_AUDIT.md`). Run 1 ikut menghitung tepi lubang mata dan mulut; run 2 hanya kontur luar (koreksi dicatat).
  - Samping: beda warna di batas ΔE 2,8, lebih kecil dari beda wajar kulit foto (3,5). Pori kulit base lebih halus (0,71).
  - Bawah: ΔE 2,8 (wajar 3,2), 1 wajah di atas 6.
  - Atas (dahi): ΔE 5,8, 6 wajah di atas 6, tapi batasnya hampir selalu di garis rambut, yang biasanya tertutup rambut 3D.
  - Lonjakan lokal di tepi jambang/jenggot (04, 08, 11) dan lubang cakupan di alis kiri 10.
  - Menunggu screenshot pengguna dari game: di mana batasnya paling terlihat.
- **Screenshot pengguna + ukuran pita detail (2026-12-08):** pengguna mengonfirmasi warnanya sudah menyatu, tapi kulit foto terlihat seperti tempelan karena kulit base lebih halus. Ukuran per ukuran detail: terang-gelap (L*) kulit foto 1,6–1,8× kulit base di semua pita 1–16 px; warna (a*, b*) hampir sama. Arah yang diusulkan: ratakan terang-gelap kulit foto setingkat kulit base, fitur wajah dijaga. Belum dikoding.
- **Uji penghalus detail kulit foto `detail_match` (2026-12-08, TIDAK LULUS, kode dikembalikan):** planner menyusun rencana, pengguna minta langsung dieksekusi dan dites; kritik Gemini dilewati karena pengguna sedang pergi. Gerbang dikunci sebelum hasil (`G:\Penyimpanan\Okarin_Tahap1\tekstur\halus\RENCANA_HALUS.md`); laporan `LAPORAN_HALUS.md`.
  - 13 wajah, dibangun off/on; build terbukti deterministik.
  - Lulus: G3 (warna dan batas), G5 (tahi lalat 0,99), G6 (preset jenggot sama 13/13, relief normal ±1 %, 1,46 detik).
  - Gagal: G1/G2 (rasio L* 1,74/1,73/1,76/1,83/1,63 jadi 1,73/1,63/1,74/1,77/1,61) dan G4 (texel fitur di tekstur akhir p99 1,3–4,3, dari pengangkat bayangan dan cat jenggot sesudahnya).
  - Diagnosis: di kulit jauh dari fitur detail turun ke 0,73–0,75×, tapi 50–60 % ketidakrataan ada dalam 12 px dari alis, mata, hidung, bibir, jenggot, tepi rambut, yang sengaja dilindungi.
  - Patch `detail_match.patch` di folder yang sama. Lembar A/B buta (`lembar_ab_1..3.jpg`) menunggu penilaian pengguna.
  - Penilaian buta pengguna (G7): baru sedikit lebih baik di 5 dari 13 wajah, lama di 2, tidak ada beda di 3; di 04, 07, 13 yang lama disebut "detail baik tapi tidak merata ke base". G7 gagal. Dari samping beda foto dan base masih terlihat.
- **Uji opsi kulit base ikut detail foto (2026-12-08, wajah 07 saja, kode aplikasi tidak diubah):** arah dari pengguna, detail foto diratakan ke seluruh wajah. Varian dipasang sementara lewat monkeypatch `synthesize_side_skin` (`G:\Penyimpanan\Okarin_Tahap1\tekstur\rata\`, laporan `LAPORAN_RATA.md`).
  - v1: pita L* base dipetakan ke sebaran pita foto. Base jadi berbintik, tapi polanya pori base yang diperkuat.
  - v2: detail kulit base < 16 px diganti tambalan acak kulit polos foto. Pola belang foto menyambung ke samping, rahang, dan leher; lipat rahang base ikut memudar.
  - Keputusan jenggot sama; waktu build 33–35 detik. Lembar `lembar_07.jpg` dan `zoom_07.jpg` menunggu pilihan pengguna. Belum dicek di game.
  - Catatan PK Face Rebuilder: tidak ada log PK di repo, sesi lama, atau folder di drive (kedalaman 3); yang tercatat hanya nilai slidernya (hapus bayangan 0,51, warna base 0,70).
  - Putaran 2 (permintaan pengguna: v2 cukup baik, tapi samping mata dan pelipis tidak tertutup; bandingkan dengan LaMa, unduhan diizinkan):
    - LaMa: `lama_fp32.onnx` (Carve/LaMa-ONNX, Apache-2.0, 208 MB, SHA-256 cocok) di `G:\...\tekstur\lama\model\`; jalan di CPU (DirectML gagal di FFT-nya).
    - Penyebab celah v2: penyambung tepi (push_pull + multiband) menimpa pita di luar tepi foto; kulit foto miring di pelipis (detail 0,5–0,8× pipi) tidak disentuh; telinga ikut berubah.
    - v2b (sesudah penyambung, + kulit foto miring, telinga dari masker template): kulit tepi foto yang masih halus 9 % → 3 %, detail di luar foto 1,15× pipi.
    - v3 LaMa: hasilnya mulus (detail di luar foto 0,30×, lebih halus dari sekarang 0,42×), 68,8 detik. LaMa kalah.
    - Sisa pita mulus pelipis bawah–jambang di v2b berasal dari langkah rambut sesudah kulit wajah (detail 2,27× di prehair → 1,33× di akhir); wilayah tahap 2, belum disentuh. Belum dicek di game.
  - Putaran 3 (pengguna: fokus v2b dan LaMa; area yang dilingkari, pelipis bawah sampai depan telinga, masih mulus; samping dihaluskan sedikit; LaMa diperluas):
    - Area yang dilingkari dicat ulang oleh langkah rambut (`hair.transplant`) sesudah kulit wajah. Varian sekarang berjalan lagi sesudah langkah itu, hanya di kulit yang diubahnya.
    - v2c (v2b + sesudah rambut, pori 0,85×, belang 0,6×): area itu bertekstur; detail di luar foto 0,98× pipi; 43,6 detik; jenggot sama.
    - LaMa cincin (v3b) dan LaMa yang hanya melihat kulit foto (v3c): tetap mulus (0,20–0,26× pipi, lebih halus dari sekarang 0,42×), 212–331 detik, dan v3c membuat garis potong di depan telinga. LaMa tidak bisa memperluas pori; v2c yang terbaik. Belum dicek di game.
  - Putaran 4: pengguna memilih tampilan LaMa v3c ("natural banget"), hanya ada bercak hitam di depan telinga. Penyebabnya sudut ubin LaMa yang mengisi sampai ke tepinya tanpa contoh di seberang. v3d (tiap ubin hanya menyimpan bagian tengah, margin 64 px) menghilangkan patch itu; tidak ada sambungan ubin lain; jenggot sama. Kendala produk: 452,7 detik per wajah di CPU (DirectML gagal di FFT model) dan model 208 MB. Belum dicek di game.
  - Putaran 5: v3d ditolak pengguna ("nurun lagi kayak v0"); yang diminta hanya bercak itu yang hilang. Penyebab putaran 4 ternyata salah: tahap wajah v3c bersih, bercak datang dari satu ubin putaran LaMa kedua (sesudah langkah rambut). v3f (tanpa putaran kedua) membuka garis terang tahap wajah di pelipis kanan, jadi ditolak. v3g = v3c persis, ditambah penjaga yang mengganti gumpalan gelap/terang 4-16 px di putaran kedua (lebih kuat dari detail tahap wajah; ambang 1,5x sebaran kulit foto, dikunci sebelum build) dengan detail tahap wajah. Hanya 2 tempat berubah (bercak dan satu gumpalan kecil di garis rambut atas), 1.900 texel; sisanya identik dengan v3c. Belum dicek di game; ambang belum diuji di 13 wajah.
  - Putaran 6: v3g dibuat untuk 12 wajah lain atas permintaan pengguna (cek di game). Waktu build 337-721 detik per wajah (v0 30-47 detik). Pemeriksa bercak tidak menghapus tahi lalat atau garis jenggot; satu bintik terang kecil di wajah 11. Wajah 02, 03 dan 13 punya cacat di depan telinga (sudut ubin, garis tegak, noda) dari LaMa tahap wajah, yang tidak dijaga pemeriksa. 9 wajah lain tanpa cacat jelas.
  - Putaran 7: cacat 02, 03, 13 diperbaiki atas permintaan pengguna. Penyebabnya: isian LaMa mentah adalah sapuan abu-abu, jadi setiap tangga nada di dalamnya jadi garis lewat detail 16 px (02: dua ubin beda nada; 03: tangga di dalam satu ubin dekat tepi isian; 13: bentuk gelap buatan LaMa). Lima cara gagal atau kurang (isi ulang pita, detail per ubin, rujukan per ubin, geseran per ubin, perataan halus). v3m = v3g + pemeriksa bercak juga di tahap wajah dengan detail tekstur asli sebagai rujukan: 02 bersih, 03 dan 13 tinggal bekas samar, 07 tetap sama. Folder v3m/<nn>/999<nn>; belum dicek di game.
  - Putaran 8 (2026-12-09): v3m dibangun untuk 9 wajah lain; ke-13 wajah kini seragam di v3m/<nn>/999<nn>. Waktu build 273-382 detik. Tidak ada garis ubin terlihat di 50/90 derajat; jenggot, noda dan kerutan tetap. Sisa kecil: garis tegak samar di leher paling bawah tengah (05, 09), kemungkinan tertutup kerah. Menunggu cek pengguna di game.
- **Status:** hidung selesai; tekstur wajah: `detail_match` gagal (G7 5/13); uji opsi: pengguna memilih tampilan LaMa v3c, v3g = v3c tanpa bercak depan telinga; v3m menghapus cacat ubin tahap wajah di 02 (03, 13 tinggal bekas samar), dibangun untuk ke-13 wajah uji dan foto Bonomi (ID FL 170827); cek game Bonomi: sisi wajah dan leher menyatu, tetapi bercak terang di tengah dahi (batas dahi terbuka dan bekas poni di dalam area foto, juga ada di v0) terlihat dengan rambut pendek; v3o (pita tepi foto di dahi diisi ulang, terang-gelap dijembatani) menghapus tepi dan helai rambut itu di Bonomi (G1 lulus, G2 77 % dan G3 1,15 % gagal tipis), 13 wajah belum dicek; LaMa kini jalan di GPU lewat DirectML (model diubah bentuknya, matematika sama), build v3o 434 -> 89 detik; v3o di 13 wajah: tidak ada cacat baru dan dahi 09 ikut rata, tetapi gerbang terkunci G1/G2/G3 tidak lulus (ukurannya ikut menghitung cat rambut, peralihan lembut, dan beda CPU/GPU); cek game Bonomi v3o: bercak dan helai dahi hilang di 3 sudut, area pita lebih halus daripada pipi, pengguna menerima v3o sebagai perbaikan dahi; kendala kecepatan (sekitar 5 menit di CPU, di GPU sekitar 1,5 menit); draf rencana port v3o ke GUI ditulis (`G:/Penyimpanan/Okarin_Tahap1/tekstur/rata/RENCANA_PORT_v3o.md`: modul `skinfill.py`, opsi `skin_fill` mati sebagai bawaan, satu model `lama_512_dml.onnx` untuk CPU dan GPU, gerbang G1-G9); model 182 MB di ZIP tidak muat batas 438,5 MB, pengguna memutuskan model ikut paket rilis (M1, ZIP boleh naik, perkiraan ~620 MB) dan rilis memakai GPU (`onnxruntime-directml` 1.24.4, gerbang G10); uji percepatan GPU (di folder `percepat/`): FP16 rusak, lebih sedikit potongan mengubah tampilan, jadi v3o dipakai apa adanya (~70-90 detik per wajah di GPU); menunggu persetujuan rencana.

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
   - Bersihkan kunci duplikat historis di `lang.py` (`lang.EN`). Sebelumnya tertulis 23, ternyata 52; **selesai di D1**.
   - Pertimbangkan build `.venv-build` dengan `onnxruntime-directml` saat merilis `v1.2.0` agar user exe rilis juga langsung mendapat akselerasi DirectML (ukur kenaikan ukuran ZIP dulu; saat ini `DirectML.dll` ~18,5 MB uncompressed / ~7 MB ZIP!).

---

## Diparkir: kembali ke v1.1.0 (2026-12-09)

Pengguna memutuskan kembali ke kode rilis `v1.1.0` (tag, commit 677e367) untuk menyusun ulang tahap. Isi dokumen ini, dan semua commit sesudah v1.1.0 (tahap A–D, Poin 2, Tahap 1, rencana port v3o `G:/Penyimpanan/Okarin_Tahap1/tekstur/rata/RENCANA_PORT_v3o.md`), tetap ada di cabang `poin2-kulit-kepala`. Keputusan terakhir yang belum dijalankan: model LaMa ikut paket rilis, dan rilis memakai `onnxruntime-directml`. Rencana port belum disetujui, dan tidak ada kode v3o di aplikasi.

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
