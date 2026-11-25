# Catatan pengembangan — Okarin Face Generator (foto → face PES 2021)

Ditulis 2026-11-24, untuk konsultasi. Kondisi: cabang `v2-ai`, rilis terakhir **0.1.7-beta**
(tag `v0.1.7-beta`, 2026-11-18). Sejak itu sekitar 52 commit belum dirilis (lihat `CHANGELOG.md` > *Belum dirilis*).

---

## 1. Apa aplikasinya

Aplikasi desktop Windows (PySide6) yang membuat **face PES 2021** (mod sider/livecpk) dari **satu foto depan**
pemain. Foto samping/¾ opsional dan saat ini hanya dipakai untuk menambal tekstur samping.

Keluaran per pemain: folder face (`#Win/face.fpk` berisi `face_high.fmdl`, `hair_high.fmdl`, `face_diff.bin`)
dan tekstur (`sourceimages/#windx11/*.ftex`: wajah, normal, rambut, lengan, paha), plus miniface. Format FMDL,
FPK, dan FTEX dibaca dan ditulis sendiri (`fmdl.py`, `fpk.py`, `ftex.py`).

**Ide intinya: tidak membuat kepala dari nol.** Aplikasi memilih **base** (face jadi dari library ±9.800 face
Konami / patch) yang paling mirip, lalu:
1. mengubah bentuk mesh base mengikuti foto;
2. menempelkan foto ke tekstur base;
3. mengambil rambut dari **donor** (face lain di library) dan mencangkokkannya;
4. jenggot dari foto (dilukis) dan/atau kartu jenggot 3D dari donor jenggot.

## 2. Struktur kode (modul utama)

| Modul | Isi |
|---|---|
| `gui.py`, `viewport.py`, `lang.py` | GUI 7 tab (Foto, Generate, Shape & Texture, Edit Texture, Preview, Install, Settings), viewport OpenGL dengan slider live, terjemahan EN |
| `fit.py` | Pipeline utama: `make()` → `solve()` (bentuk) → proyeksi tekstur → jenggot → `finish_hair()` (rambut, tulis file) |
| `landmarks.py` | MediaPipe Face Landmarker (468 titik + iris), `load_photo` |
| `flame.py` | Model kepala **FLAME 2023 Open** (CC-BY-4.0): fit ke landmark + kedalaman AI, lalu transfer bentuk ke base sebagai medan RBF padat |
| `depthface.py` | **Depth Anything V2 Small** (ONNX) + kalibrasi ridge ke kedalaman landmark |
| `shape.py` | Medan deformasi (RBF landmark + medan padat FLAME + slider kepala/telinga/leher) |
| `texproj.py` | Proyeksi foto ke UV, penghapusan bayangan (delight, SH 3D, cermin satu sisi), pencocokan warna, sambungan |
| `beard.py`, `beard3d.py` | Deteksi jenggot dari foto, hapus jenggot base, lukis jenggot, preset jenggot library, **jenggot 3D otomatis** (indeks + ranking) |
| `hairmatch.py`, `hair.py`, `hairfit.py`, `hairshape.py`, `hairgen.py`, `donorstyle.py` | Ranking donor rambut (siluet + render-dibaca-seperti-foto + warna + jenis), cangkok rambut, penyesuaian siluet rambut ke foto, slider rambut |
| `library.py` | Indeks library base (landmark render, warna kulit), ranking base |
| `facediff.py`, `owneye.py`, `mouth.py`, `silhouette.py`, `body.py` | Bola mata (face_diff.bin), mulut tertutup, kualitas & jenis foto, lengan/paha |
| `portrait.py`, `raster.py` | Renderer CPU (pratinjau, miniface, pembacaan donor) |
| `dev/` | Benchmark & audit (lihat §5) |

Dua lingkungan Python: GUI memakai Python global (PySide6), pipeline memakai `.venv` (mediapipe, onnxruntime).
Rilis memakai PyInstaller (`packaging/facebuilder.spec`, `.venv-build`): satu folder, dua exe (GUI + worker).

## 3. Alur generate (otomatis)

1. **Foto** dimuat (cut-out transparan diletakkan di atas latar terang), lalu dicek: ada wajah orang, ukuran, buram, cahaya, menoleh.
2. **Base**: `library.rank`, berdasarkan bentuk landmark + warna kulit, hanya base ber-UV template (agar rambut bisa dicangkok).
3. **Bentuk** (`fit.solve`):
   - FLAME di-fit ke 468 landmark + kedalaman AI;
   - selisih FLAME foto vs FLAME base → medan padat di wajah base;
   - lalu *precision pass* landmark (mata, mulut) dan pencocokan bukaan kelopak.
   - Pengaman: kedalaman AI dibuang bila menonjolkan satu mata.
4. **Tekstur**:
   - jenggot dan tato leher base dihapus;
   - foto diproyeksikan ke UV per texel (masker wajah MediaPipe, menjauh dari telinga/rambut/tepi gambar);
   - hapus bayangan, cocokkan warna ke base, perbaiki sambungan.
5. **Jenggot**: jenggot foto dilukis ke seluruh zona; diganti preset library terdekat (helai Konami, bentuk dari foto); kartu 3D dari donor jenggot otomatis, diwarnai ke jenggot foto.
6. **Rambut**:
   - donor #1 dari ranking dicangkok (`hair_high.fmdl` + tekstur + cat kulit kepala);
   - tinggi kepala disamakan dengan ubun-ubun foto bila rambut donor tipis (build ulang sekali);
   - siluet rambut disesuaikan ke foto;
   - warna rambut diwarnai ke foto.
7. Lengan/paha polos sewarna kulit, bola mata, miniface, `fitcache_<id>.npz` (untuk slider live di GUI).

Waktu: ±40–70 detik per face (CPU).

## 4. Yang baru sejak 0.1.7 (belum dirilis)

- **Bentuk wajah dari FLAME + kedalaman AI.** Error permukaan wajah pada benchmark sintetis 1,62 → ±1,49 mm.
- **Penghapusan bayangan:**
  - SH 3D tersedia, tapi **mati secara bawaan** setelah QC;
  - cermin bayangan satu sisi;
  - telinga tidak lagi gepeng.
- **Rambut:**
  - indeks donor dibaca dari render seperti foto;
  - warna terlihat;
  - jenis keriting/lurus, pilihan manual Panjang/Lurus;
  - urutan manual dan pewarnaan.
- **Jenggot 3D otomatis** (indeks 2.430 donor berjenggot).
- **Tato leher bawaan base dihapus**; foto memudar sebelum tepi gambar.
- **Tinggi kepala otomatis** (rambut tipis).
- **Lengan/paha selalu ditulis**, polos, sewarna kulit.
- **Foto tanpa wajah ditolak.**
- **Foto samping:** dulu dicoba untuk kontur (outline + titik klik), hasilnya lebih buruk, jadi kini **hanya untuk tekstur**. Tombol titik samping disembunyikan.
- **Overhaul Pembacaan dan Penerapan Tekstur (Kalibrasi Albedo In-Game PES + Bebas Waxy):**
  - **Kalibrasi Albedo In-Game PES (`texproj.pes_skin_target` + `harmonize_base`)**: Dari pengukuran 400 tekstur `face_bsm_alp.ftex` asli Konami di library (`L* = 24,5–59,3`, median `47,8`), foto mentah studio yang terlalu terang/pucat (`L* = 72–80`), terkena lampu neon dingin (`227081`), atau *over-saturated* (Arema) kini dipetakan dulu ke target albedo natural Fox Engine PES (`L_pes = clip(0.575 * Lp + 11.0, 23.5, 58.0)` + penyeimbangan gamut `a*, b*` sehat sesuai tingkat kecerahan). Base (telinga/leher/pelipis) diharmonisasi ke target albedo PES tersebut, lalu foto diproyeksikan dengan `skin_match: 75`, `base_color: 15`, `delight: 25` — hasil menyatu natural dengan pencahayaan in-game PES & tubuh, sekaligus tetap mempertahankan 85% detail asli wajah foto tanpa terlihat waxy/lilin. (Lembar uji: `dev/testset/hasil/lembar_pes_albedo_test.jpg`.)
  - **Relight bebas distorsi warna**: `texproj.relight` menaikkan `L` saja tanpa membalik kroma `a*, b*` antar-sisi wajah, menghilangkan noda asimetris oranye/cokelat.
  - **Fit kamera presisi tinggi**: `fit_camera` memberi bobot 3x pada fitur inti wajah (mata, hidung, mulut) untuk penyelarasan tekstur sub-milimeter.
- **Peningkatan Algoritma Pemilihan Base Face, Rambut, dan Jenggot (2026-11-25):**
  - **Base Face (`library.py`)**: Weighted Procrustes ter-vektorisasi (mata/alis/hidung 2,5x; mulut/rahang bawah 0,6x dan 0,2x saat senyum/mulut terbuka) + 8 rasio proporsi struktural (`face_ratios`) + penalti warna kulit non-linear moderat (`L_WEIGHT = 0.75`) + preferensi base bebas jenggot tebal saat foto klimis. Memperbaiki base yang sebelumnya meleset pada wajah senyum/lonjong (`adrien-rabiot-beard`, `nicola`, `635336`, `Pablo Oliviera`, `Syahrul Trisna`).
  - **Rambut (`hairmatch.py`)**: Menghapus jurang cliff IoU pada zona kosong (`EMPTY_TAU = 50.0`), bobot `look` adaptif (`LOOK_W = 0.30` terskala luas masker look), penalti tipe rambut kontinu dan panjang 2 arah di seluruh 9.336 donor (`donor_style.json` + `hair_type.json`). Hasil: `hit@10` naik 7→8, `MRR` naik 0,390→0,394+, median rank turun ~4x, perbaikan visual drastis pada `Julian Guevara`, `Luiz Gustavo`, `Pablo Oliviera`, `4cb434e7` (lembar perbandingan di `dev/testset/hasil/banding_pemilihan_claude_vs_baru.jpg`).
  - **Jenggot (`beard.py`, `beard3d.py`)**: Cap bonus grain (+0,16), perbaikan `is_goatee` berbasis `jaw_grain < 1.0` (membedakan bayangan rahang kulit gelap dari jenggot penuh pada `238282`), dan ranking `beard3d` per zona (kumis/dagu/rahang) + konsistensi kategori `donor_style.json` (memperbaiki `adrien-rabiot-beard`, `238282`, `16497807`, `simon graves`, `Matheus Blade`).
- **Perbaikan Kepala Ketarik/Panjang, Warna Lengan/Paha, HairFit 4-Dimensi, & Build Library Cepat (2026-11-25):**
  - **Rambut keriting & foto asli (`fit.py`, `hairmatch.py`)**: `pick_hair` membaca `rgb_raw` (sebelum `closed_mouth`), dan `curly_conf` menggabungkan `photo_curly` + `photo_straightness` (`cisse` kembali ke keriting `101191`).
  - **Anti kepala ketarik/lonjong (`library.py`, `fit.py`)**: `HORN_MM` 6,3 → 5,5 mm (menghindari tanduk dahi `136765` pada `nicola`); `crown_gap` mengabaikan foto berambut puncak tebal (`want - want_skin > 0.30`, memperbaiki dahi alien `Walisson Maia`); `HEAD_AUTO_MAX = 8 mm`.
  - **Warna lengan/paha sewarna kepala (`body.py`, `export.py`)**: `body.face_skin` kini mengambil pipi bersih di atas kumis + leher bawah (bebas kontaminasi jenggot yang dulu menggelapkan lengan/paha Nicola -26 poin; kini `dE = 0,2–1,3`) dan terverifikasi ikut sepaket di export `.zip`/Sider.
  - **HairFit 4-dimensi & HairGen**: `hairfit.py` kini otomatis menyesuaikan `hair_top`, `hair_volume`, `hair_sides`, dan `hair_fringe`; `hairgen.py` ditambah arah sisiran *Belah tengah*.
  - **Build Library jauh lebih cepat**: `hairmatch.py visual` menggabung `colors` + `looks` sekali `load_scene` pada 256px (internal 512px); `beard3d.index` melewati ~74% face klimis via `donor_style.json` dan merender 512→256px; `default_workers` naik ke maks. 12. (Lembar verifikasi: `dev/testset/hasil/lembar_verifikasi_6perbaikan.jpg`.)
- **Polish Dagu/Jenggot, Proporsi Kepala/Dahi, & Checkbox Rambut AI di Tab 02 (2026-11-25):**
  - **Hindari base `beard == 'long'` (`library.py`)**: Penalti `0,005` pada base berjenggot panjang di semua foto (menghindari dagu/rahang melorot bawaan base `173699` pada `nicola` → kini `130060`, serta dahi raksasa base `116150` pada `Walisson Maia` → kini `129508`) dan perluasan penalti `beard == 'full'` (+`0,004`) untuk foto klimis (`chin < 0.22` dan `jaw < 0.22`).
  - **Kompresi kepala/dahi lonjong (`fit.py`)**: `crown_gap` kini tetap menurunkan tengkorak (hingga `HEAD_AUTO_DOWN = -12 mm`) bila dahi telanjang atau tinggi keseluruhan kepala+tengkorak jauh melampaui foto (memperbaiki `Syahrul Trisna` `-12,0 mm` dan `Walisson Maia` `-5,5 mm`), sambil tetap melarang penarikan ke atas untuk volume rambut (`HEAD_AUTO_MAX = +8 mm`). (Lembar verifikasi: `dev/testset/hasil/lembar_verifikasi_final.jpg`.)
  - **UI Rambut AI pindah ke Tab 02 (`gui.py`, `lang.py`)**: Checklist `Generate rambut dengan AI (dari foto)` + pilihan Mode & Arah sisiran kini berada di Tab 02 tepat di bawah pemilih model donor rambut (menonaktifkan pemilih donor saat dicentang). `dev/smoke_gui.py` lulus **18/18 OK**.
- **Perbaikan 3 Temuan QC Tambahan dari Claude (2026-11-25):**
  - **Luiz Gustavo (`library.py`)**: Bobot landmark diseimbangkan (`1,5x` mata/alis/hidung; kontur rahang tetap `1,0x` saat mulut tertutup; `0,12 * rat_errs`) agar kontur pipi/pelipis/rahang yang tidak disentuh `refine` FLAME tetap akurat sejak pemilihan base — `Luiz Gustavo` kembali memilih `131552` dengan **`shape = 0,83`** (sebelumnya `1,54` di `42378`).
  - **Pablo Oliviera (`hairmatch.py`)**: `curly_from_coh` kini mensyaratkan `pc >= 0.48` (tidak lagi menghukum afro mekar saat DINOv2 menolak gimbal) — `Pablo Oliviera` kembali ke afro **`34102`** (`siluet 0,942`), sementara `cisse` tetap keriting pendek `101191` dan `Walisson Maia` mendapat `106513`.
  - **238282 (`hairmatch.py`)**: `recolor_to` kini mengangkat kecerahan donor *vantablack* (`donor_L < 14`) ke hitam alami PES (`L ≈ 21–22`), menurunkan `hair_dE` `238282` (`133440`) dari `7,9 → 6,4` sekaligus `shape` membaik `3,90 → 3,38`. (Lembar verifikasi: `dev/testset/hasil/lembar_verifikasi_claude3.jpg`.)
- **Penyempurnaan Seam Tekstur Pipi/Pelipis & Overhaul Rambut AI v3 (2026-11-25):**
  - **Seam tekstur mulus (`texproj.py`)**: Hapus hard cutoff `cover > 0.01`, tambah ekstrapolasi `push_pull` sebelum `multiband` 6-level + fade luar halus, perlebar transisi `ear_z` (8→18 mm), `seam_correct` `sig = size/32`, default `feather=5, shrink=6, side_limit=18`. Menghilangkan garis sambungan di pipi samping/pelipis (`Walisson Maia`, `Pablo Oliviera`, `cisse` — lembar `dev/testset/hasil/lembar_verifikasi_seam.jpg`).
  - **Rambut AI v3 (`hairgen.py`, `fit.py`, `gui.py`)**: Rombak total menjadi 2 mode berkualitas tinggi — Mode 1 **AI Adaptif (3D Sculpt + Hairline)** yang membentuk ulang siluet 3D + poni + hairline UV setara kualitas donor Konami, dan Mode 2 **AI Prosedural (Helai Berlapis)** dengan medan orientasi helai foto + cincin konsentris 2 lapis + base volume cap anti-celah (lembar `dev/testset/hasil/lembar_verifikasi_hairgen_v3.jpg`).
  - **Redesign UI Studio + 5 Tema Warna (`gui.py`, `lang.py`)**: Navigasi pindah ke sidebar kiri (`226px`), tambah Top Menu Bar (`File`, `Edit`, `Library`, `Tampilan`, `Bantuan`) & Header Bar cepat, panel log bawah *collapsible*, serta 5 tema warna aksen ganti *live* (**Cobalt Blue**, **Emerald Studio**, **Crimson Red**, **Amber Pro**, **Monochrome**) tersimpan di `gui_settings.json`. `dev/smoke_gui.py` lulus **19/19 OK**.
  - **Audit & Peningkatan AI Hair v3.1 (11 foto, 5 kategori, 2026-11-25)**: Mode 1 Adaptif kini berbasis render alpha-tested (`hairfit.coverage` 384px) + penjaga IoU anti-regresi + hairline sewarna scalp donor (bebas bayangan di bawah poni menggantung 3D seperti `16497807`); rata-rata 11 foto naik `SegIoU 0,588 → 0,610 (+0,022)` dan `CamIoU 0,398 → 0,424 (+0,025)` (terbesar: `238282 +0,169`, `16497807 +0,081`, `701961 CamIoU +0,128`). Mode 2 Prosedural kini memakai material keriting/lurus sesuai foto + clumping + kunci hairline + klip siluet, dan ditandai `(eksperimen)` di UI (`dev/testset/hasil/lembar_hairgen_11kategori.jpg`, `lembar_hairline_closeup.jpg`).
  - **Perombakan Total AI Hair v4 — Sintesis Mesh 3D Multi-Lapis Native FMDL (2026-11-26, `fmdl.py`, `hairgen.py`, `gui.py`, `lang.py`)**: Menggantikan metode tanam-ulang kartu donor (`regrow` lama gagal parah pada `Julian Guevara` karena donor `156823` berisi 360 quad 0,5 mm tersembunyi di dalam tengkorak & shell `-37 mm`) dengan **sintesis mesh 3D rambut baru secara langsung ke `hair_high.fmdl`** lewat `fmdl.replace_mesh_geometry` (normal keluar, tangen aliran helai, AO vertex color, skinning `sk_head`, CW winding FMDL, update LOD & bbox). Arsitektur 3 lapis (*Layer 0 Base Cap* bebas celah + *Layer 1* ~330 kartu pita melengkung lebar + *Layer 2* ~240 kartu siluet/hairline/spiky/curly/long + analis kolom atlas otomatis `analyze_atlas` + cat *scalp undercoat & barber fade* ketat tanpa rembesan leher/mata). Diverifikasi 7 kategori (`Julian Guevara`, `Syahrul Trisna`, `Walisson Maia`, `Pablo Oliviera`, `16497807`, `635336`, `nicola`) di `dev/testset/hasil/lembar_hairgen_v4_7kategori.jpg` (semua penuh menutup kulit kepala, 88–100% outward CW, `dev/smoke_gui.py` **19/19 OK**). Label UI Mode 2 diperbarui menjadi `AI Generatif 3D (Sintesis Rambut Penuh)`.
  - **Perbaikan Audit Claude — Warna Rambut Gelap & AI Hair v4.1 (2026-11-26, `hairmatch.py`, `hairgen.py`, `fit.py`)**:
    - `hairmatch.recolor_to`: Hapus *bypass* angkat `L<14` (`78a0aab0` kini `{}`), batasi `sat >= -35` untuk rambut gelap/berwarna dan apit `scalp_sat` ke `[-30, +30]` (menghilangkan rambut abu-abu pucat pada `nicola` & `78a0aab0`).
    - `hairgen.py` & `fit.py`: Atlas lurus murni (`gx/gy >= 4.5` → `231`, menolak `47819` bergelombang), *flat camber* & alur sisiran lurus koheren + deteksi poni tirai/penuh, rambut panjang 15–28 cm (10-segmen), variasi tonal & kilau per kolom (`_prepare_strand_atlas`), serta penjaga otomatis kategori gimbal (`pc >= 0.72`) & anti-regresi `SegIoU` (otomatis ke AI Adaptive pada donor bila `ai_iou < donor_iou - 0.03`).
    - Benchmark 11 foto 5 kategori (`dev/testset/hasil/lembar_hairgen_v41_11kategori.jpg`): **rata-rata `SegIoU` Donor `0,463` → AI v4.1 `0,564` (`+0,102`)** (`16497807 +0,474`, `Pablo +0,347`, `238282 +0,221`, `images (1) +0,136`, `Cisse +0,056`, `635336 +0,044`, `Camarda +0,005`; ekstra `78a0aab0 +0,002`). `dev/smoke_gui.py` **19/19 OK**.

## 5. Cara mengukur

- `dev/benchmark.py [--render]`:
  - set uji `dev/testset/daftar.csv` (17 foto dengan donor rambut "benar" berlabel manusia);
  - ranking rambut hit@1/MRR;
  - bacaan jenggot vs label;
  - `--render` membuat semua face + lembar kontak + nilai per face. Nilai itu: bentuk = RMS landmark render vs foto dalam % jarak mata; selisih warna kulit dan rambut (Lab); tinggi ubun-ubun.
- Benchmark bentuk sintetis (render base sebagai "foto", fit ke base lain, ukur error permukaan padat):
  - `dev/multiview_audit.py`, `dense_util`;
  - hasil di `work/dense_bench*.log`.
- `dev/delight_audit.py`: base dirender dengan cahaya diketahui, ukur sisa cahaya di tekstur.
- `dev/hair_manual_eval.py`: ranking rambut dengan pilihan manual Lurus/Panjang.
- `dev/smoke_gui.py`: 19 pemeriksaan GUI tanpa layar.

**Angka terakhir** (QC ke-5 setelah overhaul tekstur, 2026-11-25; lembar kontak baru di `dev/testset/hasil/lembar_20261124_235854.jpg` dan json `benchmark_20261124_235854.json` dibanding QC-4 `benchmark_20261124_220052.json`):
- **Warna Kulit (`skin_dE`):**
  - Rata-rata error warna kulit turun drastis dari **12,42 menjadi 5,27** (penurunan error **57,5%**).
  - Foto dengan perbaikan terbesar: `78a0aab0` (18,7 → 4,3), `238282` (16,1 → 2,7), `images (1)` (13,9 → 2,4), `adi` (13,9 → 4,5), `16497807` (16,7 → 7,6), `116934015` (15,8 → 7,0), `701961` (9,0 → 1,0).
  - Wajah tidak lagi tampak kusam, abu-abu, atau berlapis lilin (*waxy*); rona pipi dan leher tetap mempertahankan 85–90% warna foto manusia asli.
- **Bentuk (`shape`):**
  - Tetap stabil dan sangat baik: rata-rata 1,59% (QC-4: 1,61%), dengan 11 dari 16 berstatus sangat baik (<1,5%).
- **Peringatan Tekstur:** 0 warning / 0 traceback pada seluruh 16 foto uji.
- **Rambut:** donor benar di #1 pada 6 dari 16 foto (MRR 0,39, stabil).
- **Jenggot:** bacaan jenggot cocok dengan label kecuali stubble tipis (terbaca klimis) dan kumis + dagu tipis (terbaca kambing).
- **AI Hair v4.2 & Audit Warna Putaran 2** (2026-11-26; lembar `dev/testset/hasil/lembar_hairgen_v42_11kategori.jpg` & `lembar_hairgen_v42_extra.jpg`, 11 foto 5 kategori + 3 ekstra):
  - **11 Foto 5 Kategori**: Rata-rata **Donor `SegIoU 0,440` (`dE 5,8`, `35,2s`) → AI v4.2 `SegIoU 0,550` (`+0,110`, `dE 5,0`, `54,2s` CPU)**, FMDL 100% valid, `dev/smoke_gui.py` lulus **19/19 OK**.
  - **Perbaikan Warna (`hairmatch.py`, `fit.py`, `gui.py`)**: Pewarnaan `hair_dye` (98% + kompensasi chroma `1.35x`) / `scalp_dye` otomatis untuk target berwarna hangat dari donor gelap/kehijauan + pewarnaan ulang base sendiri pada base non-template (`p270039`: cokelat hangat `Lab [53,132,129]`, `dE 3,1`, `C=4,1` di Donor & AI); sampling persentil tergelap + kompensasi kulit kepala tembus untuk rambut cepak (`Nicola`: `photo_lab=[32,128,127]`, `recolor={}`, Donor hitam bersih `IoU 0,683` tanpa perak/ungu, AI cepak gelap `Lab [33,132,132]`, `dE 5,9`, `IoU 0,650`).
  - **Penjaga `SegIoU + dE` non-template & GUI (`fit.py`) + perbaikan poni `adapt_to_photo` (`hairgen.py`)**: Aktif pada GUI Tab 02 & base non-template, menilai `SegIoU` sekaligus warna rambut (`dE` ke foto) serta mensyaratkan `+0,05 IoU` untuk menggantikan donor lurus Konami yang sudah kuat (`ref_iou >= 0,58`). Hasilnya `Syahrul` otomatis fallback ke base sendiri (`IoU 0,486`), `78a0aab0` memilih donor cokelat berponi `159621` (`54s`) alih-alih helm prosedural, `Nicola` tetap di cepak AI (`dE 5,9`, `IoU 0,650`), `adapt_to_photo` hanya menimpa geometri jika IoU naik `> +0,015` (menghilangkan celah oranye di poni 3/4 `16497807`), `238282` bersih tanpa tepi pelipis abu-abu (`0,656`, `dE 1,1`, `49s`), waktu rata-rata AI turun dari `84–125s` menjadi `54,1s` CPU.

## 6. Masalah yang masih terbuka

1. **Pemilihan rambut** masih lemah: siluet 2D + warna. Rambut panjang diikat/disisir ke belakang tampak pendek dari depan. Keriting otomatis belum andal. DINOv2/CLIP sebagai pencocok sudah dicoba dan hasilnya lebih buruk.
2. **QC pengguna: hasil di game 0.1.7 terasa lebih "solid"** daripada versi pengembangan ini. Tiga penyebab sudah ditemukan dan diperbaiki:
   - SH-3D delight menambah bercak dan warna oranye; kini mati secara bawaan;
   - kedalaman AI menonjolkan satu mata; kini dibuang bila tidak simetris;
   - penyamaan bukaan kelopak membuka mata terlalu lebar (melotot); kini hanya boleh menutup.
   
   Belum dipastikan apakah FLAME membuat kontur depan lebih buruk di game. Di renderer kita, mematikannya tidak lebih baik.
   Pelajaran: fitur yang menang di benchmark sintetis (audit cahaya, error permukaan) bisa kalah di foto nyata. QC visual per foto tetap wajib sebelum rilis.
3. **Bercak bawaan base di luar jangkauan foto**: bayangan cambang/fade di depan telinga (Camarda di base 60744), rongga mata gelap pada foto bercahaya atas (78a0aab0).
4. **Pratinjau ≠ game**: renderer CPU kita berpencahayaan datar. Belum ada cara render "seperti game" untuk QC otomatis.
5. **Belum dicek di game**: posisi iris/bola mata, lengan/paha (paha butuh Thighmod di Garuda Patch), jenggot 3D, tinggi kepala.
6. **Foto dengan rambut menutupi dahi atau latar ramai** (logo di belakang kepala) membuat ukuran ubun-ubun dan masker wajah meleset.

## 7. Pertanyaan untuk konsultasi

- Apakah ada cara lebih baik mencocokkan **gaya rambut dari satu foto** ke library donor 3D (±9.300) selain siluet 2D + warna? Misalnya model rekonstruksi rambut 3D dari foto, atau embedding yang dilatih untuk gaya rambut (DINOv2/CLIP umum gagal).
- **Kontur wajah dari satu foto:** FLAME + Depth Anything V2 memberi ±1,5 mm di benchmark sintetis. Adakah metode yang terbukti lebih baik untuk *transfer* bentuk ke mesh base dengan topologi tetap (bukan FLAME topology)? Misalnya DECA/EMOCA/MICA/SMIRK.
- **Delighting tekstur wajah** dari satu foto studio tanpa artefak di jenggot/rambut: SH orde 2 di atas normal mesh gagal di area jenggot dan dagu. Adakah model albedo wajah yang ringan dan bisa jalan di CPU (ONNX)?
- **Bagaimana mengukur kualitas "seperti di game"** secara otomatis, agar regresi tidak lolos ke rilis?

## 8. Batasan proyek

- Harus jalan di CPU Windows biasa, offline, sebagai exe. Model di `models/` (±160 MB).
- Lisensi model harus mengizinkan distribusi (FLAME CC-BY-4.0, Depth Anything V2 Small Apache-2.0, DINOv2 Apache-2.0, MediaPipe Apache-2.0).
- Format PES 2021 (FMDL/FTEX) dan UV template Konami: hanya base ber-UV template yang bisa menerima cangkok rambut.
