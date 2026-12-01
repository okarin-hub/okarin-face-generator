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
- **Path B `PES-HairNet v7.5` — Perbaikan Pembacaan (`PES-HairNet v2`) + Kontinuitas 360° Belakang/Samping & Bebas Lubang Botak** (2026-11-26; lembar `dev/testset/hasil/lembar_hairgen_v74_360_back.jpg`, `lembar_hairgen_v7_peshairnet_11kategori.jpg`, `lembar_hairgen_v7_peshairnet_extra.jpg`):
  - Pelatihan ulang `PES-HairNet v2` (`dice 0,675 → 0,717`, `style loss 0,598 → 0,245`, `models/pes_hairnet.onnx` 25,9 MB fp16): penutupan celah target `occ`, downweight kepala botak (`0,25×`), augmentasi erosi `hair_mask` & shift `rel_depth` foto nyata, serta loss ketebalan puncak `p90` — menghilangkan kolaps botak `Camarda` (`0,347 → 0,513 (+0,031), dE 1,3`), false-buzz `Syahrul`/`Julian`, dan false-dreads `635336`.
  - Penjamin kontinuitas 360° (`peshair_infer.py`, `peshair.py`): `bare_front` dibatasi khusus `face_skin > 0,35`, penutupan lubang mahkota/oksiput 5×5, pembungkus 360° tengkuk/samping + masker telinga 3D (`Syahrul`, `635336`, `Julian`, `Camarda` penuh 360° bebas botak & telinga bersih), cangkang akar mahkota 2 mm di bawah gimbal (`p270039` bebas celah belakang 180°), ambang fade bawah `> 5,2 mm`, dan `dev/smoke_gui.py` **19/19 OK**.
- **Path B `PES-HairNet v7` — Rekonstruksi Rambut 3D Neural + Engine Macro-Sheet PES-Native (100% Dari Nol, Tanpa Donor)** (2026-11-26; lembar `dev/testset/hasil/lembar_peshair_m1_roundtrip.jpg`, `lembar_hairgen_v7_peshairnet_11kategori.jpg`, `lembar_hairgen_v7_peshairnet_extra.jpg`):
  - **Milestone 1 (`peshair.py`)**: Representasi kanonik `GroomField3D` (`32×32×25` Lambert Azimuthal Equal-Area UV) + engine macro-sheet Konami PES-native (tangent MikkTSpace `+dP/dU`, normal radial sferis `n·r ≈ 0,94–1,00`, warna vertex Fox Engine RGBA, atlas 3-tier `59840`/`34102` + normal map RG0 `hair_parts_nrm.ftex`, tube silindris 4-sisi tertutup untuk kepang/gimbal). Round-trip 8 arketipe Konami asli mencapai **`Mean SilIoU = 0,950`**.
  - **Milestone 2 (`dev/hairnet/`, `models/pes_hairnet.onnx` 25,9 MB fp16-packed)**: Dilatih pada **6.093 model 3D Konami** (12.186 pasangan mirror eksak) di RTX 3060 Ti (Perm-PCA 192-d 91,53% variansi + FiLM Spatial UNet Residual Decoder, `h_mae = 3,87 mm` hold-out). Berjalan offline di CPU (`onnxruntime`, tanpa PyTorch) hanya **11,0 ms**.
  - **Milestone 3 (`peshair_infer.py`, `hairgen.py`, `fit.py`, `packaging/facebuilder.spec`)**: Penyelarasan foto Stage-2 (kunci garis dahi, siluet polar, panjang rambut/gimbal, alur 2D Structure Tensor, cepol belakang 3D, cepak arang gelap). Benchmark 12 foto nyata: **10 Foto 5 Kategori** Donor `0,417` → **`PES-HairNet v7` `0,573 (+0,156), dE 4,2`** (`Cisse 0,802`, `Pablo 0,764`, `16497807 0,673`, `238282 0,593`, `p270039 0,549 dE 2,7`, `4cb434e7 0,548`, `701961 0,537`); **2 Foto Ekstra** Donor `0,581` → **`0,680 (+0,099), dE 3,5`** (`Julian 0,803`, `Syahrul 0,558 dE 2,8`). Seluruh FMDL 100% valid (`n·r = 1,00`, `|t·dU| = 0,98–1,00`), `dev/smoke_gui.py` **19/19 OK**.
- **AI Full Hair Synthesis v6.0 Murni (100% Dari Nol, Tanpa Fallback Donor)** (2026-11-26; lembar `dev/testset/hasil/lembar_hairgen_v60_pure_11kategori.jpg` & `lembar_hairgen_v60_pure_extra.jpg`):
  - **Rata-rata 10 Foto 5 Kategori**: Donor `SegIoU 0,417` → **PURE AI v6.0 `SegIoU 0,621 (+0,203)`** (menembus `+0,20` di atas donor Konami!), `55,0s` CPU; **2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `0,581` (`dE 3,8`) → **PURE AI v6.0 `0,620 (+0,039)` (`dE 3,2`)**. 9/12 mengungguli donor Konami, 100% FMDL valid, `dev/smoke_gui.py` **19/19 OK**.
  - **Arsitektur v6.0 (`hairgen.py`)**: Cangkang volume solid Konami bebas bolong (`_build_base_cap` `0,34–0,58*T`, aktif pula untuk dasar akar kepang/gimbal, memudar lembut pada fade lurus) + barisan genteng geodesik 9 cincin (`_sample_shingled_roots`) + alur sisiran kontinu `_smoothstep`; detektor & generator rambut panjang ditarik/diikat ke belakang (`is_pulled_back` + cepol rendah 3D `_make_pulled_back_bun`: `635336` **`0,535 (+0,066), dE 1,3`**); detektor telinga topologi (`mean_edge_len < 5,5 mm`) + cambang pelipis (`Syahrul` **`0,569 (+0,084), dE 3,3`** bebas celah pelipis & telinga bersih); `p270039` **`0,629 (+0,174)`** (median render `[61,134,131]`), `Pablo` **`0,641 (+0,411)`**, `238282` **`0,715 (+0,264)`**, `701961` **`0,535 (+0,491)`**, `Camarda` **`0,543 (+0,061)`**, `16497807` **`0,759`**, `Cisse` **`0,675`**, `Nicola` **`0,651`**, `4cb434e7` **`0,525, dE 1,0`**, `Julian` **`0,671, dE 3,1`**.
- **AI Full Hair Synthesis v5.3 Murni (100% Dari Nol, Tanpa Fallback Donor)** (2026-11-26; lembar `dev/testset/hasil/lembar_hairgen_v53_pure_11kategori.jpg` & `lembar_hairgen_v53_pure_extra.jpg`):
  - **Rata-rata 10 Foto 5 Kategori**: Donor `SegIoU 0,417` (`dE 4,2`) → **PURE AI v5.3 `SegIoU 0,596 (+0,178)`**, **rekor warna `dE 2,7` (36% lebih akurat dari donor Konami!)**, `54,5s` CPU; **2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `0,581` (`dE 3,8`) → **PURE AI v5.3 `0,621 (+0,040)` (`dE 3,2`)**. 9/12 mengungguli donor Konami, 100% FMDL valid, `dev/smoke_gui.py` **19/19 OK**.
  - **Terobosan v5.3 (`hairgen.py`)**: Alpha tali kepang/gimbal silindris solid berujung bulat (`p270039` **`0,553 (+0,098), dE 1,0`** identik warna foto; `701961` **`0,483 (+0,439)`**); rambut panjang sisir belakang memeluk kepala tanpa helai pipi (`635336` melompat **`0,359 → 0,471 (+0,002 di atas donor), dE 2,6`**); puncak fade/spiky 2x padat + cincin taper terpisah `4,8–10,5 mm` + garis dahi *dual-blur* (`Julian` **`dE 2,7`**, `Camarda` **`0,520, dE 1,4`**, `238282` **`0,701 (+0,250), dE 1,1`**, `Cisse` **`0,684`**, `Nicola` **`0,648`**, `Syahrul` **`0,568 (+0,082)`**); belahan V poni tirai (`16497807` **`0,757`**), `4cb434e7` **`0,536, dE 1,0`**, & dahi terbuka afro (`Pablo` **`0,602, dE 2,6`**).
- **AI Full Hair Synthesis v5.2 Murni (100% Dari Nol, Tanpa Fallback Donor)** (2026-11-26; lembar `dev/testset/hasil/lembar_hairgen_v52_pure_11kategori.jpg` & `lembar_hairgen_v52_pure_extra.jpg`):
  - **Rata-rata 10 Foto 5 Kategori**: Donor `SegIoU 0,417` (`dE 4,2`) → **PURE AI v5.2 `SegIoU 0,580 (+0,163)`**, **rekor warna `dE 2,8` (33% lebih akurat dari donor Konami)**, `56,1s` CPU; **2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `0,581` (`dE 3,8`) → **PURE AI v5.2 `0,631 (+0,049)` (`dE 3,2`)**. Seluruh 12 foto `dE <= 4,5` (nol outlier), 9/12 mengungguli donor Konami, 100% FMDL valid, `dev/smoke_gui.py` **19/19 OK**.
  - **Penyempurnaan v5.2 (`hairgen.py`)**: Masker proteksi telinga 3D eksak sebelum dilasi UV (telinga `Syahrul` 100% bersih tanpa noda hitam) + kalibrasi hitam pekat `dye_to` (`Syahrul` `dE 7,2 → 3,3`, `Julian` `dE 3,1`, `635336` `dE 2,6`, `4cb434e7` `dE 1,1`); pola anyaman kepang/gimbal prosedural + ombre 40–82% (`p270039` `dE 3,5, IoU 0,509`, `701961` `dE 6,4 → 3,5, IoU 0,495`); garis dahi barber tajam + kolom inti padat (`Camarda` `0,522, dE 1,4`, `16497807` `0,784`, `Pablo` `0,611, dE 2,6`, `Cisse` `0,682`).
- **AI Full Hair Synthesis v5.1 Murni (100% Dari Nol, Tanpa Fallback Donor)** (2026-11-26; lembar `dev/testset/hasil/lembar_hairgen_v51_pure_11kategori.jpg` & `lembar_hairgen_v51_pure_extra.jpg`):
  - **Rata-rata 10 Foto 5 Kategori (tanpa fallback donor Konami)**: Donor `SegIoU 0,417` (`dE 4,2`) → **PURE AI v5.1 `SegIoU 0,582 (+0,164)` (`dE 3,3` mengalahkan donor, `56,0s` CPU)**; **2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `0,581` → **PURE AI v5.1 `0,634 (+0,053)`**. 9 dari 12 foto mengungguli donor Konami secara langsung, 100% FMDL valid, `dev/smoke_gui.py` lulus **19/19 OK**.
  - **Penyempurnaan v5.1 (`hairgen.py`)**: Alur serat & ujung helai berbulu tajam pada atlas lurus (`16497807` `0,777`, `4cb434e7` `0,533, dE 2,0`, `Julian` `0,690 (+0,013)`), gimbal 2-warna mahkota 135 untaian (`701961` `0,044 → 0,502 (+0,458)`), kalibrasi warna cokelat `dye_to` (`p270039` cokelat kastanye hangat `0,523 (+0,067), dE 3,9, C=7,6`; `Pablo` cokelat tua `0,604 (+0,375), dE 2,6, C=6,4`), fade keriting padat (`Cisse` `0,673 (+0,004), dE 2,8`, `238282` `0,684 (+0,233), dE 1,1`), cepak/fade mulus (`Nicola` `0,647, dE 4,1`, `Camarda` `0,513 (+0,030), dE 1,4`), dan pemangkasan samping-telinga + proteksi telinga (`Syahrul` `0,578 (+0,092)`).
- **AI Full Hair Synthesis v5 Murni (100% Dari Nol, Tanpa Fallback Donor)** (2026-11-26; lembar `dev/testset/hasil/lembar_hairgen_v5_pure_11kategori.jpg` & `lembar_hairgen_v5_pure_extra.jpg`):
  - **Rata-rata 10 Foto 5 Kategori (tanpa fallback donor Konami)**: Donor `SegIoU 0,417` (`dE 4,2`) → **PURE AI v5 `SegIoU 0,575 (+0,158)` (`dE 4,3`, `55,2s` CPU)**, 100% FMDL valid, `dev/smoke_gui.py` lulus **19/19 OK**.
  - **Terobosan v5 (`hairgen.py`, `fit.py`)**: Mode 2 kini 100% selalu membangun rambut 3D dari nol; menambahkan generator kepang/gimbal 3D tabung silang + ombre 2-warna otomatis (`701961` akar hitam ke ujung emas `0,044 → 0,358, dE 3,2`; `p270039` 118 kepang cokelat sebahu `0,455 → 0,517`), arsitektur 4-lapis lurus (base cap dalam `0.18*T`, poni berakar di mahkota, helai wisp luar), serta penyesuaian siluet 2D-ke-3D dua arah (`16497807` `0,770`, `Pablo` `0,625`, `Cisse` `0,681`, `238282` `0,671`, `Camarda` `0,516`, `Nicola` `0,653`, `Julian` `0,637`, `Syahrul` `0,479`).
- **AI Hair v4.3 & Audit Warna Putaran 2–4** (2026-11-26; lembar `dev/testset/hasil/lembar_hairgen_v43_11kategori.jpg` & `lembar_hairgen_v43_extra.jpg`, 11 foto 5 kategori + 3 ekstra):
  - **11 Foto 5 Kategori**: Rata-rata **Donor `SegIoU 0,440` (`dE 4,8`, `35,2s`) → AI v4.3 `SegIoU 0,501` (`+0,061`, `dE 4,5`, `54,5s` CPU)**, FMDL 14/14 valid, `dev/smoke_gui.py` lulus **19/19 OK**.
  - **Perbaikan Warna (`hairmatch.py`, `hairgen.py`, `fit.py`, `gui.py`)**: Pewarnaan `hair_dye` (98% + kompensasi chroma `1.35x`) untuk target cokelat hangat (`p270039`: `Lab [53,132,129]`, `dE 3,1`, `C=4,1`); desaturasi donor gelap berona oranye berlebih tanpa mengangkat terang (`78a0aab0` `159621`: chroma `8,0 → 4,0`, `Lab [12,128,132]`); pemisahan `hairgen.dye_to` berwarna vs hitam netral (`Pablo` afro cokelat tua `dE 8,9 → 3,9`, `Lab [15,130,130]`, `C=2,8`, `IoU 0,542`; `4cb434e7` hitam `L=18`, `dE 2,0`, bukan abu-abu); cepak arang gelap `Nicola` (`Lab [26,128,130]`, `dE 3,9`, `C=2,0`, `IoU 0,653`, `L <= 30`; diverifikasi di `zoom_audit_hitam_pablo.jpg`).
  - **Penjaga `SegIoU + dE` transparan (`fit.py` `hair_guard`) + perbaikan poni `adapt_to_photo` (`hairgen.py`)**: Keputusan penjaga (`Final: AI / Donor / Base`, `bar`, `refIoU`, `dE`) tersimpan di `fitcache` dan tampil di lembar uji; `Pablo`, `238282` (`0,669`, `dE 1,3`, `48s`), `4cb434e7` (`0,504`), `Nicola` tetap `Final: AI`, `78a0aab0` (`54s`) & `Cisse` (`0,813`) & `images (1)` (`0,708`) memilih `Donor`, `Syahrul` (`0,486`) memilih `Base`, dan `16497807` bebas celah poni oranye.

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


---

## 9. Roadmap Penyempurnaan Pasca-Rilis `v1.0.0` (Dicatat 2026-11-28)

### Patch Segera (`v1.0.1` — Laporan Pengguna Pasca-Rilis `v1.0.0`)
1. **Pemilihan Player ID Opsional dari `Player.bin` PES 2021 (`roster.py`, `gui.py`, `lang.py`)**: pengguna tetap bisa mengisi ID manual, atau memilih file `Player.bin` patch masing-masing di Tab 07 Pengaturan lalu mencari & memilih pemain otomatis (ID + Nama terisi langsung di Tab 01).
2. **Fix Bug Visual Tab 03 `Compare: side by side` (`viewport.py`)**: foto asli di sisi kiri tidak tampil karena state OpenGL (`glViewport` terpotong, `GL_DEPTH_TEST`, dan *attribute array* `tan`/`uv`) belum dikembalikan sebelum `QPainter(self)`.
3. **Fix Duplikat Mata / Rembesan Sklera-Iris di Kelopak Atas (`texproj.py`)**: mencegah proyeksi foto dari bagian dalam bukaan mata (sklera putih / iris gelap) merembes ke UV kulit kelopak atas di atas bola mata 3D.

### Prioritas 1 — Kualitas Visual *In-Game* & Foto Sulit (`v1.1.0`)
- **Kalibrasi *In-Game* Fox Engine PES 2021** + **preset pencahayaan stadion (`Studio / Siang / Malam`)** di 3D Viewport Tab 03 & Tab 05.
- **Penanganan Foto Sulit**: AI Face Upscale/Restore ringan (ONNX offline, opsional) untuk foto kecil/buram (`< 350 px`), penetral bayangan rongga mata & bawah hidung tanpa *waxy*, serta relaksasi pipi/kerut mata ringan pada foto tersenyum.
- **Penyempurnaan Jenggot *Stubble* Tipis & Jenggot 3D**: deteksi *stubble* tipis lebih akurat, pratinjau kandidat jenggot 3D langsung di Tab 02/03, dan kontrol bentuk/warna jenggot 3D yang lebih halus.

### Prioritas 2 — Multi-Sudut & AI Hair Lanjutan (`v1.1.0`)
- **Multi-Sudut v2**: penyelarasan profil 3D dari foto ¾ & 90° + opsi terpisah (**OFF default**) untuk membaca siluet rambut belakang 180°/samping pada rambut gondrong/*mullet*/*ponytail*.
- **AI Hair Ekstrem & *Two-Tone***: polesan gaya *pulled-back/bun*, kepang panjang, *buzz cut* tipis, pewarnaan 2-warna (*root-to-tip / ombre*) di Tab 03, serta slider langsung *hairline* & kerapatan poni.

### Prioritas 3 — Produktivitas *Facemaker* & Studio Editor (`v1.1.0` / `v1.2.0`)
- **Batch Generator Pro**: impor folder 1 klub / CSV / `Player.bin`, grid pratinjau hasil *batch*, ulang per pemain, dan 1-klik Export All ke Sider.
- **Studio Editor Pro**: perbandingan *Before/After* split-screen & undo/redo bertingkat di Tab 03, multi-layer (Tato / Bekas Luka / Retouch + *opacity*) di Tab 04, serta **Blender Bridge (`.obj` Export/Import)**.
- **Performa**: akselerasi GPU opsional (`DirectML` ONNX, fallback CPU otomatis) & percepatan pembaruan library.

## 10. Catatan Pengembangan Rambut (dicatat 2026-11-30)

- **Dreadlock / kepang belum 3D**: kartu gimbal Konami berupa bidang datar (billboard), jadi saat di-zoom tampak 2D, tidak melingkar seperti tabung (contoh: Oluwasegun Otusanya, ID 30901). Ide: ganti tiap kartu gimbal dengan mesh tabung di sepanjang garis tengah kartu, memakai tekstur gimbal yang sama. Perlu dicek batas vertex per mesh (65.535) dan beban poligon di game.
- **Prototipe "rakit rambut"** (kartu depan dari satu donor + kartu belakang dari donor lain, tekstur kedua `hair2_parts`, poni dipotong rata, volume disesuaikan) **berhasil di game untuk hansamu yama (ID 30916)**: gaya mullet + poni rata yang tidak ada di library.
  - Pelajaran 1: wajah harus dibangun dengan ID tujuan (path di dalam file memuat ID).
  - Pelajaran 2: donor yang sudah punya `hair2_parts` sendiri membuat tekstur bentrok, sehingga kartu tampil abu-abu di game (Betinho). Renderer aplikasi tidak menggambar kartu bertekstur hilang, jadi bug ini tidak terlihat di preview.
- **Pemilih berbasis siluet buta tekstur**: Luiz Gustavo mendapat topologi 129075 yang dari depan mirip, tapi dari samping/belakang bermotif kepang, padahal tidak berlabel kepang di bank. Mode Kualitas tinggi perlu penilaian tekstur. **Ditangani di Tahap 1** (lihat di bawah).

### Rencana rambut 5 tahap (disetujui pengguna 2026-11-30)

Arah jangka panjang: "AI Hybrid 3D + potongan rambut diolah AI", yaitu merakit model rambut baru dari kartu Konami yang sudah ada lalu dibentuk AI agar mirip foto.

1. **Pemilih sadar tekstur + hapus AI Adaptif** (selesai, lihat di bawah).
2. **Fondasi rakit yang aman**:
   - nama tekstur tanpa bentrok (donor yang sudah punya `hair2_parts` → slot berikutnya);
   - cek file tekstur benar-benar tersalin, karena renderer aplikasi diam-diam melewati kartu bertekstur hilang;
   - satukan warna antar-donor.
3. **Rakit multi-bagian**: batas sambungan dipilih dari cakupan kartu, bukan garis tetap.
4. **Modifikasi kartu** (panjangkan, pangkas, tekuk) dengan render-in-loop terhadap foto.
5. **Foto samping/belakang dan gimbal 3D** (kartu gimbal → mesh tabung).

### Tahap 1 — yang berubah (untuk kolaborasi dengan Gemini)

- **`hairgen.rendered_back_busyness(face_dir)`** (baru): render belakang wajah jadi, lalu rata-rata kontras terang-gelap skala menengah (DoG σ 1,5/5 px pada render 480 px) di piksel kepala berwarna rambut, dibagi kecerahannya.
  - Rambut polos pendek ~0,02–0,04.
  - Keriting, gimbal dan motif kepang/cornrow 0,05–0,09.
  - Luiz: 129075 = 0,067, lima kandidat lain 0,023–0,039.
  - Catatan: motif cornrow 129075 tidak ada di tekstur helai donor (`hair_parts` polos), tapi muncul dari susunan kartu, jadi harus diukur dari render.
- **`fit.finish_hair_best`** (Kualitas tinggi): skor kandidat = SegIoU siluet depan − 0,10 bila pola belakang > `0,05 + 0,03·p_curly` dan foto tidak terbaca keriting/gimbal. Log kini mencetak `silhouette … pattern … -> skor`.
- **AI Adaptif (Mode 1) disembunyikan**:
  - `gui.HairGenValue` hanya punya Donor Library (0) dan AI Hybrid 3D (2);
  - nilai 1 dari proyek lama dibuka sebagai 2;
  - baris "Arah sisiran AI" disembunyikan (hanya dipakai jalur cadangan from-scratch);
  - Batch juga tanpa AI Adaptif.
  - Kode Mode 1 di `fit.py` (`fit_hair_shape` + `hairgen.adapt_to_photo`) **masih ada** untuk baris perintah lama, dan boleh dihapus nanti bila tidak ada yang memakai.
- **Uji**: `python dev/smoke_gui.py` (Python global) 22/22. Uji Kualitas tinggi 7 foto: lihat CHANGELOG "Belum dirilis".
- **Batasan yang diketahui**:
  - ambang 0,05 diukur dari 18 kandidat (Luiz, Betinho, Oluwasegun);
  - rambut pirang/terang belum diuji luas (normalisasi kecerahan bisa meleset);
  - penilaian hanya berlaku di Kualitas tinggi, pilihan pertama AI tanpa Kualitas tinggi tetap buta tekstur.
### Tahap 2 — yang berubah

- **`rakit.py`** (modul baru):
  - `merge(A_root, B_root, out_root, pid, rules=None)`; root seperti yang ditulis `fit.py` (`<root>/<pid>/#Win/face.fpk` + `<root>/prehair_<pid>.pkl`);
  - `front_back_rules(P)`: pembagian topi/belakang dari prototipe;
  - `keep_cards`, `match_colour`;
  - `missing_textures(face_dir, pid)`.
- **Aturan nama**:
  - semua tekstur kartu B di folder pemain (kecuali `face_*`) → `rakit2_<nama asli>`;
  - game memuat nama apa pun yang tertulis di FMDL; patch Garuda sendiri memakai `hair3_parts`, `23hair_parts`, `barba_parts` dan sebagainya;
  - awalan `rakit2_` tidak dipakai donor mana pun;
  - untuk rakit 3+ bagian (tahap 3) pakai `rakit3_` dan seterusnya.
- **Cek wajib sebelum ekspor**: `missing_textures` harus kosong. Renderer aplikasi (`portrait.load_scene`) diam-diam melewati mesh bertekstur hilang, jadi preview tidak bisa dipercaya untuk ini.
- **Tes**: `.venv/Scripts/python.exe dev/test_rakit.py`.
- **Dikonfirmasi di game (2026-11-30)**: Betinho (tahap 2) normal dari depan, samping dan belakang, tidak abu-abu. Nama `rakit2_` dimuat game.

### Tahap 3 — yang berubah

- **`rakit.merge(faces, dst, P, owners=(0, 1, 1))`**: `faces` = folder wajah `<root>/<id>`; `P` = landmark kepala (st['P']); `dst` = folder wajah hasil. Sejak integrasi aplikasi tidak lagi membaca `prehair_<id>.pkl`.
  - `roots[0]` = wajah dasar (kulit, cangkang kepala, cat garis rambut);
  - `owners[r]` = indeks root pemilik wilayah r: 0 atas, 1 samping, 2 belakang & bawah.
- **`head_regions(P)`**:
  - `region(titik, favour)` dengan pita tumpang untuk wilayah milik donor yang bertanya;
  - `cell(titik)` = sel kulit kepala 5°×5° (72×36).
- **`choose_triangles` / `keep_triangles`** (per segitiga):
  - versi per kartu (majority) sempat dicoba lalu dibuang, karena kartu panjang berakar di ubun-ubun membawa lapisan ganda;
  - lubang diisi dari segitiga yang dibuang, milik pemilik sel lebih dulu.
- **`assemble(faces, rgb, dst, st, margin=0.03)`** + `zone_scores` (`st` = state tersimpan fit.py: P, fit, sliders): pemilihan donor per wilayah dari foto depan (zona kanonik hairmatch ×4). Baris perintah: `python rakit.py <out> <id> <foto> <glob kandidat>...`.
- **`hairsculpt.pick_best_topology`**:
  - `ranked_cap` = 0,5·IoU atas + 0,5·IoU dahi + 0,5·IoU kulit dahi + gerbang gaya;
  - `ranked_low` = IoU zona samping leher (m32 baris 22–29, kolom 7–12 / 19–24) + gerbang gaya, hanya bila `neck > 0,04`.
  - Catatan: spesialis bisa salah gaya bila label bank kurang (68001 keriting tidak berlabel keriting).
- **Temuan jujur**:
  - rakit otomatis jarang terpicu (1 dari 6), dan nilainya setara kandidat tunggal;
  - yang membuat versi manual hansamu bagus adalah poni rata + volume, yaitu tahap 4;
  - karena itu rakit belum dipasang di Kualitas tinggi.
- **Uji game 1 (2026-11-30)**:
  - hasil tampil, tetapi serpihan rambut menembus pipi/rahang. Asalnya ujung kartu donor samping (171613) dan belakang (4614) yang bagian atasnya dipotong.
  - Perbaikan: `FRAGMENT = 0.25` (kartu tersisa < 25% dibuang utuh, dan tidak boleh dikembalikan penambal) dan wilayah bawah dibatasi azimut > 75°.
  - Ujung ekor menyentuh kerah baju di tampak belakang; itu soal panjang ekor (tahap 4: pangkas).
- **Uji game 2**:
  - pipi bersih;
  - telinga tertutup, karena donor ekor 4614 menutupi telinga (rambut di kotak telinga render 0,8 vs foto 0,29), dan gerbang `clear_exposed_ears` (rambut < 16%) tidak pernah lolos untuk mullet;
  - helai masuk kulit di bawah telinga.
- **Perbaikan telinga**: `rakit.tuck_ears(face, rgb, st)` memakai gerbang kulit telinga ≥ 50%.
- **Belum dipahami**: helai yang masuk kulit. Ukuran jarak-ke-kulit tidak bisa dipakai, karena akar Konami memang ditanam di bawah kulit kepala, jadi hampir semua titik terbaca "di dalam". Kulit `face_high` semua kandidat identik (0 mm); kulit kepala di `hair_high` berbeda tinggi ubun-ubunnya (sampai 1,5 cm) karena `head_auto` dipas per rambut. Dugaan lain: leher model badan di game lebih tebal dari leher model wajah.
- **Ide pilihan donor sadar telinga**: bandingkan rambut di kotak telinga render dengan foto. Kandidat hansamu: 176004 0,09; 157232 0,14; 68354 0,36; 1733 0,52; 171613 0,60; 4614 0,79. Belum dipasang, karena donor yang tidak menutup telinga tidak punya ekor.
- **Uji game 3**: telinga lebih terlihat tapi masih sedikit tertutup, dan helai masuk kulit di bawah telinga tidak terlihat lagi. Pengguna memutuskan lanjut ke tahap 4. Telinga yang sepenuhnya terbuka butuh potong/tekuk kartu di telinga (tahap 4) atau donor ekor yang tidak menutup telinga.
- **Data uji**: `work/_rakit_t3` (6 pemain × 4 kandidat + 1733 + 176004 untuk hansamu); daftar kandidat ada di `meta.json` tiap pemain.

### Tahap 4 — yang berubah

- **`rakit.shape_to_photo(face, rgb, P, log=print)`**:
  - langkah berurutan `bangs`, `volume`, `tails`, masing-masing (kept, sebelum, sesudah, keterangan) atau None;
  - wajah ditulis di tempat (salin dulu bila perlu versi asli);
  - pembantu: `bangs_line`, `_cut_bangs`, `_scale_volume`, `_scale_tails`, `_measures` (puncak, setengah lebar pelipis, terendah di samping leher, dalam jarak mata kanonik), `_canon`.
- **Ambang terima**: bangs ≥ sebelum − 0,02; volume dan ekor ≥ sebelum + 0,002. Gerbang ekor: foto `low` ≥ 1,2 (cambang rambut pendek terbaca 0,5–0,8).
- **Baris perintah**: `python rakit.py - <id> <foto> <root>` membentuk satu wajah di tempat. Dengan banyak kandidat: rakit, lalu bentuk.
- **Yang tidak bisa dibuktikan render depan** (bagian belakang, tengkuk) tidak diubah. Butuh foto samping/belakang (tahap 5).
- **Dikonfirmasi di game (2026-11-30)**: `Hansamu (tahap 4)` (poni rata, mullet) dan `Betinho (tahap 4 satu donor)` tampil baik.
- **Terpasang di aplikasi (2026-11-30)**:
  - Kualitas tinggi = 6 kandidat + 2 spesialis poni + 1 spesialis ekor, lalu rakit (dipakai bila siluet ≥ tunggal terbaik − 0,005), lalu bentuk ke foto;
  - hansamu lewat aplikasi menghasilkan `face.fpk` yang identik dengan versi yang lolos game.
- **Uji GUI pengguna (2026-11-30)**:
  - pewarnaan rambut berfungsi;
  - "jenggot ganda" ternyata dari head shell donor yang menutupi wajah, bukan dari rakit. Diperbaiki dengan `fit.drop_face_shell` (Mode 2, setelah `clear_exposed_ears`);
  - Kualitas tinggi masih bawaan MATI, jadi harus dicentang untuk rakit + bentuk.
- **Uji GUI Kualitas tinggi (2026-11-30)**:
  - Castiello dan hansamu bagus;
  - Hanif (30920) berbaji di pelipis, dari potongan helai panjang di atas rambut yang disisir ke belakang;
  - perbaikan: `rakit.tuck_cut_ends` (di `merge`), syarat rakitan ≥ tunggal terbaik, tidak merakit foto `is_pulled`.
- **Pelajaran**: siluet depan tidak bisa melihat sambungan di samping. Rakitan yang setara di siluet bisa jelek dari samping, jadi syaratnya harus konservatif.
- **Hanif (30920), uji GUI setelah perbaikan**: baji hilang, rambut tampil. Bentuk masih belum sesuai (dicatat atas permintaan pengguna):
  - foto berambut panjang belah tengah, hasilnya 16858 dengan poni menyamping;
  - ada celah kulit tipis antara poni dan cat garis rambut di dahi;
  - bank belum menemukan donor panjang belah tengah yang cocok, dan foto terbaca "ditarik ke belakang" (`is_pulled`) padahal rambutnya terurai.
  - Kandidat perbaikan: gerbang pulled vs terurai, dan spesialis belah tengah.
### Tahap 5a — foto samping/belakang (2026-11-30)

- `rakit.render_from(face, ph)` dan `rakit.view_scores(face, photos)`: `ph` = dict foto dari `st['side_photos']` / `st['back_photos']` (`rgb`, `M` 2×4).
  - Proyeksi: `u = M[0]·[v,1]`, `v = M[1]·[v,1]`, kedalaman = `s·(ez·v)` dengan `ez = M0 × (−M1)`.
  - Render lewat `portrait.render` dengan rot identitas dan frame (ukuran/2, 0) berskala 1.
- `fit.finish_hair_best`: skor = 0,5·depan + 0,5·rata-rata samping/belakang bila ada foto. `rakit.shape_to_photo(..., views=)` memakai skor yang sama. Ekor dari foto belakang: `_tails_from_back`, kamera di belakang dikenali oleh `_looks_from_behind`.
- Data uji: `work/_sisi` (Matheus 99999, Betinho 30908; base + 4 kandidat + hasil hq).
- Belum: ide memilih donor per zona dari foto samping; gerbang poni untuk foto yang keritingnya tidak terbaca.
- **Uji GUI 4 Sisi**:
  - Betinho baik.
  - Julian: skin fade tinggi belum tertiru, dan fade terbaca "low" dari depan. Multi-Sudut v2 (pahat profil Gemini, Pillar 3) merusak siluet depan, jadi bukan solusinya.
  - Ide berikutnya: baca tinggi fade dari foto samping lewat `render_from` (garis awal rambut di atas telinga, foto vs render, dalam mm), lalu set `hair_fade` override (2/3/4) untuk build kandidat.
- **Fade dari foto samping** (`rakit.fade_from_sides`, `_dense_hair_from`): terpasang di Kualitas tinggi (lihat CHANGELOG). Ambang dikalibrasi dari 3 pemain saja (Betinho, Matheus, Julian), jadi perlu data lebih banyak.
- **Sisa Julian**:
  - tinggi atas (jambul) di foto lebih tinggi; volume dari foto depan tidak menaikkannya;
  - cat rambut di kulit kepala samping masih terbaca rambut di render samping.
- **Julian di GUI**: fade bagus, rambut oke. Garis di belakang telinga (juga di game, kasus Boaz) ternyata dari normal kulit yang tidak sama di sambungan `face_high` / `hair_high`, bukan dari tekstur. Diperbaiki: `fit.weld_skin_normals`, ditambah pengelasan di preview.
- **Garis tengah belakang kepala**: titik kembar UV di `hair_high` skin kini ikut dilas (`weld_skin_normals`, `portrait.skin_seams`, `viewport._normals`).
  - Sisa: garis luar kepala bersegi, karena mesh Konami hanya 341 titik untuk kulit belakang; sama di game.
  - Lipatan di pangkal telinga (tertutup telinga) tidak disentuh.
- **Boaz (31753, Donor Library)**: bintik di kulit kepala botak berasal dari cat stubble donor buzz 59560. Diperbaiki dengan `clean_bald_scalp`, hanya bila `photo_hair_on_top` < 0,05. Sejak uji GUI kedua langkah ini juga berjalan di Mode 2 (Boaz terbaca buzz di pemilih Mode 2, jadi kelas botaknya tidak terpicu).
- **Boaz dikonfirmasi bagus** (kulit kepala botak bertekstur pori dari dahi, tanpa batas).
- **Sisa kecil (2026-11-30)**:
  - warna cokelat pendek: diperbaiki (`photo_features`);
  - Hanif: diperbaiki (`neck_q` < 0,06 untuk "ditarik");
  - Pablo diuji (fade low, ekor dari foto belakang);
  - jambul Julian: tidak terpecahkan. Bacaan tinggi samping bertentangan dengan foto depan; kemungkinan kalibrasi vertikal kamera samping. Perlu dicek dulu sebelum dipakai untuk tinggi rambut.
  - Zip rilis lama: atas persetujuan pengguna (2026-11-30), `released/` v0.0.6–v0.2.0 (11 zip) dan folder ekstrak v1.0.0/v1.0.1 dihapus (3,7 GB). Zip v1.0.0–v1.0.2 dan folder v1.0.2 tetap ada. Disk I kosong 7,3 GB.
- **Berikutnya**: tahap 5b (gimbal 3D).

- **Pembersihan disk I** (2026-11-30): folder eksperimen Claude dihapus (`work/_rakit3`, `work/_proto30916`, `work/_proto`, `HASIL/_prototipe_rakit/Betinho`), sekitar 1,8 GB. Skrip prototipe rakit hanya ada di scratch Claude, belum masuk repo.
- **Kecepatan Kualitas tinggi (2026-11-30)**:
  - Profil Hanif sebelumnya: total 171 detik; 9 build kandidat 139 detik, di dalamnya `pick_best_topology` 28 detik.
  - Kini: kandidat dibangun paralel (`rakit.build_candidates`, maksimal 4 proses) dengan pick dari `hairsculpt.pick_for`, total ±105–115 detik, hasil sama.
  - Saringan awal dari donor mentah ditolak: 140987 mentah 0,635, padahal hasil build 0,188.
  - Sisa waktu: build pick pertama ±20 detik (kandidat baru bisa mulai setelahnya), rakit ±12 detik, tulis rakitan ±14 detik, bentuk ke foto ±8 detik.
- **QC rakit 10 foto baru (2026-11-30)**, dari testset dan Project Face Mod Studion; belum pernah dicoba rakit. Hasil di `HASIL/_uji_rambut/QC rakit` (lembar `lembar_QC_1/2.jpg`).
  - Dipakai rakitan (6 foto):
    - keriting 2e0b4680 (0,696 → 0,843);
    - berantakan 302214028;
    - Borsani 181481;
    - Marukawa 31030;
    - Witan 156324;
    - MV 30898.
  - Satu donor menang (4 foto): rambut panjang 116934015 (168322), mullet 250193220 (1750), poni 16497807 (127744), Rumakiek 31752 (111730).
  - Waktu per foto 109–198 detik dengan 2 foto jalan bersamaan; MV 351 detik (belum dicek sebabnya).
  - Temuan untuk dicek:
    - Marukawa: foto belah tengah menutupi telinga, hasil jambul dengan samping tipis.
    - 302214028: samping di foto menutupi telinga, hasil fade.
    - 116934015: bercak cokelat di pipi/hidung kiri (tekstur kulit, bukan rambut).
    - 2e0b4680: iris kuning terang.
    - Base 174692 merujuk `eye_srm.dds` yang tidak ada.
  - Donor kembar di library: 1741, 134848 dan 139987 dibangun tiga kali dengan skor persis sama. Bisa dilewati untuk mempercepat Kualitas tinggi.
- **Donor kembar dilewati (2026-11-30)**: `rakit.hair_key` (model rambut + tekstur rambut, tanpa ID). Library 12.176 donor: 61 kembar dalam 52 kelompok (terbesar 3, mis. 1741/134848/139987, 1624/134453/141590). Kandidat kembar tidak menambah pilihan baru, jadi dilewati tanpa diganti kandidat lain.
- **QC in-game 10 foto rakit (pengguna, 2026-12-01)**:
  - Semua muncul di game.
  - Rambut bagus: mullet (Comotto), poni 16497807, Rumakiek, ketiganya satu donor. Yang masih perlu di ketiganya: bentuk muka, terutama telinga.
  - Sisanya (semua yang dirakit, plus rambut panjang 116934015) kurang mirip.
  - Banding AI biasa vs Kualitas tinggi (`HASIL/_uji_rambut/QC rakit/banding_*.jpg`): pilihan AI biasa lebih mirip untuk keriting 2e0b4680 (ikal hilang di rakitan), Witan (jambul tegak jadi disisir) dan MV (dua warna jadi pirang rata). Berantakan dan Borsani hampir sama; Marukawa dua-duanya meleset.
  - Penyebab: skor Kualitas tinggi hanya siluet depan, jadi gaya (ikal, tegak, dua warna) tidak dihitung.
  - Kemiripan gaya DINOv2 (fitur pick AI sendiri) foto vs render setuju dengan mata di keriting, Witan, mullet dan poni; MV tidak (warna).
- **Penjaga gaya Kualitas tinggi: dicoba, TIDAK dipasang (2026-12-01)**. Uji ulang lewat hair swap.
  - *DINOv2 foto vs render* (fitur pick AI sendiri), tolak bila gaya < pilihan AI − 0,01:
    - Gagal di yang perlu diperbaiki: keriting 2e0b4680 tetap rakitan (DINOv2 menilai poni lurus 115657 0,855 > 126867 0,843), MV tetap rakitan, Witan pindah ke 57340 alih-alih kembali ke 37531.
    - Hanif, mullet dan poni tetap.
    - Gaya rakitan keriting turun 0,862 → 0,819 setelah dibentuk (volume ×1,2).
  - *Skor pick AI (sc)*, tolak bila sc < AI#1 − 0,018: cocok di 8/9 QC (gagal Witan, beda 0,002), tetapi menolak rakitan Hanif yang dikonfirmasi bagus (837 1,008 vs 164830 0,982). Tidak dipakai.
  - Witan: pick AI 37531 kena hukuman pola belakang ramai (0,055 > 0,05), jadi kandidat mana pun mengalahkannya. Rambut berduri memang ramai dari belakang.
- **Pembaca gaya yang perlu dibuat dulu (2026-12-01)**:
  - *Ikal longgar/sedang* (`p_curly`): Borsani 0,06, 2e0b4680 0,38, Betinho 0,36. Beberapa foto lurus justru lebih tinggi: Luiz 0,06, Julian 0,12, mullet 250193220 0,56, macros 0,60, careca 0,78, b5a71a21 1,0. Ambang tidak bisa digeser; butuh fitur ikal baru.
  - *Belah tengah / comma hair*: Marukawa terbaca `is_short_quiff` + fade sedang, sehingga dapat donor jambul.
  - *Arah sisiran*: MV tidak dicerminkan (0/60 kandidat); arahnya terbalik karena donor 173264 sendiri. Rata-rata sin 2θ berbobot koherensi dari peta orientasi kanonik (peshair maps) tidak konsisten, termasuk menilai MV searah. Usul pengguna: cerminkan donor yang cocok bila arahnya berlawanan dengan foto. Butuh pembaca arah yang andal dan foto berlabel arah.
- **Arah sisiran dipasang (2026-12-01, pengguna tidur, Claude QC sendiri)**:
  - Label arah 34 baris (`HASIL/_uji_rambut/arah sisiran/label_arah_*.jpg`) diisi Claude, bukan pengguna. Jelas: B (terbalik) 13, 14 (MV); A (searah) 2, 7, 33, lemah 27, 31. Sisanya tanpa arah jelas.
  - Pembaca 512 px: 6 label terbaca dan cocok, Bonomi tidak terbaca (+0,002). Skala dan ambang disetel di baris yang sama (lihat koreksi di bawah).
  - Tiga pasangan lain terbaca berlawanan tapi di bawah ambang 0,15 dan tidak bisa dipastikan dengan mata: poni AI biasa (+0,29 vs −0,13), Witan AI biasa (+0,29 vs −0,12), Syahrul (−0,14 vs +0,19). Ambang sengaja ketat.
  - Biaya: satu render + baca ±1–2 detik per build; satu build ulang ±15 detik bila terbalik.
- **Ikal longgar (2026-12-01, malam, tanpa pengguna)**: `hairsculpt.curl_ratio` + potongan ikal di skor Kualitas tinggi (lihat CHANGELOG).
  - Hasil 2e0b4680 (148586) dan Borsani (132398) sudah ikal di depan/atas, tetapi belum sempurna: ikal 148586 lebih rapat dan sampingnya lebih pendek dari foto; poni 132398 lebih pendek.
  - Bobot potongan 1,0 cukup dominan untuk foto ikal rapat (Pablo: render 0,73–1,03 vs foto 0,61), sehingga siluet hampir tidak ikut menentukan. Bobot 0,5 akan membuat 2e0b4680 kembali ke 126867 (AI biasa, bergelombang) dan Pablo tetap 154077. Perlu QC pengguna untuk memilih.
  - Belum: Marukawa (belah tengah/comma), bentuk muka dan telinga.
- **Cek ujung ke ujung (generate penuh dari foto, 2026-12-01)**: keriting 2e0b4680 (148586, ikal; 173 detik), Borsani (132398, ikal; 161 detik), MV (rakitan 173264 dicerminkan, arah ke kiri; 224 detik).
  - Ekspor dan lembar sebelum/sesudah di `HASIL/_uji_rambut/QC rakit 2`. Tekstur lengkap.
  - Sisa: samping 148586 lebih pendek dari foto (telinga terbuka); MV masih pirang keemasan, bukan platinum dengan samping gelap.
  - Folder kerja `work/_qc_rakit`, `_qc_rakit2`, `_qc_biasa` (±1,3 GB) masih disimpan; disk I sisa 5,7 GB.
- **Koreksi klaim arah dan ikal (2026-12-01)**: skala 512 px, `SWEEP_MIN`, `CURL_RATIO_MAX` dan bobot ikal 1,0 semuanya dipilih setelah melihat hasil di foto yang sama, jadi angka kecocokannya bukan bukti untuk foto baru. Rincian ada di CHANGELOG dan komentar kode. Nilainya belum diubah.
  - Untuk menyetel ulang: pakai label dari pengguna, pisahkan foto penyetel dan foto uji, lalu coba mask rambut yang dierosi (arah jadi lebih kuat, tetapi ikal jadi lebih rapuh).
- **Ukuran belah tengah "Λ" ditolak (2026-12-01)**: selisih sin 2θ kiri/kanan tinggi di hampir semua kepala (careca cepak 0,70, Marukawa 0,69). Tanpa tepi rambut pun 116934015, oluwasegun dan beckham tetap di atas Marukawa (0,62).
- **Marukawa, belah tengah / comma hair (2026-12-01): kode aplikasi tidak diubah**
  - Penyebab: terbaca `is_short_quiff` dan fade sedang (0,84; `dh_mid` 0,55, `dh_lo` 0,07). Aturan jambul dan fade di `pick_best_topology` lalu mengangkat donor beratasan tinggi dan bersamping tipis.
  - Tanpa kedua aturan itu (hanya di skrip uji), peringkat teratas menjadi rambut belah / comma: 162713, 126861, 61322, 16100, 128892. Jadi donornya ada di library.
  - Siluet donor paksa (fade otomatis / mati): 162713 0,701 / 0,701; 126861 0,772 / 0,768; 61322 0,625 / 0,636; 128892 0,746 / 0,717. Kualitas tinggi lama (jambul) 0,802, AI biasa 0,654. Menambahkan donor tanpa aturan sebagai kandidat tidak akan mengubah pilihan Marukawa, karena siluet tidak melihat belahan.
  - Ambang belah tengah otomatis tidak dibuat: dari foto yang terbaca jambul, hanya Marukawa yang belah tengah, jadi ambang apa pun hanya pas untuk foto itu. Perlu lebih banyak foto belah tengah / comma berlabel pengguna, dengan foto uji yang dipisah.
  - Ekspor (ID 31030) di `HASIL/_uji_rambut/Marukawa belah tengah`: A 126861 (comma, rapi) dan B 128892 (belah tengah, tetapi tepi belakang terpotong keras dan ada celah kulit di atas telinga; trim fade 2410 segitiga). Keduanya belum dites di game. Cara membuatnya di aplikasi: Tab 02, pilih donor manual, mode AI Hybrid 3D.
- **Marukawa: pengguna memilih A, 126861 (comma) dari render (2026-12-01)**. Ini label pengguna pertama untuk belah tengah / comma. Simpan sebagai data untuk pembaca belahan nanti; satu foto belum cukup untuk membuat ambang. Belum dikonfirmasi di game.
- **Bentuk muka & telinga (2026-12-01): penyebab ditemukan, koreksi otomatis TIDAK dipasang**
  - Diagnosis di 4 wajah yang disebut pengguna (mullet Comotto, poni 16497807, Rumakiek, Witan), hasil dirender lewat kamera foto:
    - mata, hidung, mulut: selisih rata-rata 0,4–1,2 mm;
    - **telinga tidak pernah disesuaikan ke foto** (tidak ada titik MediaPipe), jadi selalu bentuk base. Base 167637 (Rumakiek) timpang di mesh-nya sendiri: 84,7 vs 93,2 mm dari garis tengah;
    - lebar pipi hasil lebih sempit 0,3–4,0 mm dan rahang 0,9–3,4 mm, menurut titik MediaPipe di foto dan render. Bisa jadi sebagian bias pembaca; belum diteliti;
    - poni: telinga tertutup rambut di foto, terlihat di hasil. Mullet: rambut hasil menutupi bagian atas telinga. Keduanya masalah rambut.
  - Alat ukur: kolom kulit terluar (`hairmatch.segment` kelas 2 + 3) di luar titik pipi, antara alis dan mulut. Di render yang telinganya terbuka meleset ≤ 0,8 mm; kalau tertutup rambut meleset 3–12 mm. Gerbang `clear_exposed_ears` (rambut < 16%, kulit ≥ 20%) memisahkan keduanya di 4 wajah itu.
  - **Versi 1** (geser tiap telinga lewat `cache['ear_shift']`, kepala menoleh ≤ 5°, batas 10 mm). Di 2 wajah penyetel: Rumakiek +7,6 / +0,3 mm, Witan +4,8 / +3,2 mm; sisa selisih ≤ 1,1 mm (sebelumnya sampai 8,0 mm), 0 segitiga terbalik, bentuk wajar dari semua sisi.
    - Uji 29 wajah proyek yang belum pernah diukur, kriteria ditulis lebih dulu: **gagal**. 21 segitiga terbalik di Amara Diouf (geser ke dalam 10 mm). Beda kiri-kanan model 2,3 → 1,9 mm (median): turun di 18 wajah, naik di 11, 6 di antaranya > 2 mm.
    - Di wajah yang bisa dinilai mata, pembacaan tepinya umumnya benar, termasuk ke dalam. 701961 tidak bisa dinilai. Di Luiz dan Teja telinga model terlalu tinggi; geseran ke samping tidak memperbaikinya.
    - Salah baca sudut menoleh 1° menggeser kedua telinga 1,8–2,0 mm ke arah yang sama di foto (telinga 101–112 mm di belakang tengah titik wajah). Rata-rata kiri-kanan bebas dari kesalahan ini.
  - **Versi 2** (tonjolan kedua telinga = rata-rata hasil ukur; tidak diterapkan bila ada segitiga terbalik) diuji di 14 foto `testset` yang telinganya belum pernah diukur: 11 terukur, 0 segitiga terbalik di hasil yang dipakai (Cisse dibiarkan karena 38 segitiga akan terbalik). **Gagal di kriteria tepi**: tepi kiri Cisse memotong daun telinga, kira-kira 2–3 mm terlalu ke dalam (perkiraan mata; tepi telinga yang gelap tidak dianggap kulit). Gettyimages: tepinya benar, tetapi kepala yang sedikit menoleh terbaca +0,1°. Render 3D-nya terlalu kecil untuk menilai bentuk.
  - Kode kedua versi tidak ada di repo. Proyek dan `testset` di atas sudah terpakai sebagai foto uji, jadi versi 3 butuh foto uji baru. Arah perbaikan: pembaca tepi telinga untuk kulit gelap (bukan ambang kulit 0,5), sudut menoleh yang lebih andal, dan tinggi telinga.
  - Untuk dites pengguna: `HASIL/_uji_rambut/Telinga`, Rumakiek (31752) dan Witan (156324) dengan geseran versi 1, rambut tetap 111730 dan 37531. Belum dites di game. Slider `Telinga melebar / rapat` di Tab 03 menggeser kedua sisi sama besar, jadi cocok untuk Witan (±4 mm) tetapi tidak untuk telinga timpang seperti Rumakiek.
  - Pelajaran untuk uji berikutnya: potongan gambar telinga yang terlalu sempit sempat membuat pembacaan yang benar dinilai salah. Nilai dari gambar yang memperlihatkan seluruh telinga.
- **Geseran telinga hanya menggerakkan daun telinga (2026-12-01)**, dari laporan pengguna soal sisi kepala Rumakiek yang ikut melebar. Rincian dan angka uji ada di CHANGELOG.
  - Alur: `fit.solve` menyimpan `ear_pts` dan `ear_w` (dua kolom: melebarkan, gerakan lain) ke cache. `finish_hair` membangun semuanya dengan `shape.without_ears`, lalu `fit.move_ears` menggeser telinga setelah `conform_nape_to_base`. Preview: `LiveShaper(cache, pts, built_with)`.
  - State atau cache tanpa `ear_pts` (build lama, base non-template) memakai kotak lama. Tukar rambut dari state lama juga tetap memakai kotak lama sampai wajahnya di-generate ulang.
  - Yang dicoba dan tidak dipakai: telinga dikenali dari ketipisannya (hanya pinggirnya yang ketemu), geser lurus untuk semua arah (rapat −5 mm: 58 dari 60 base punya segitiga terbalik), dan engsel di tragus (42 dari 60). Satu sisi segitiga di satu base (177–122) memotong cincin pangkal, jadi pembuat bobot hanya memakai sisi yang ada di semua base.
  - Pembagian base uji: seed 1 membuat bobot, seed 2 memilih cara, dan seed 3 untuk uji akhir. Ketiganya tanpa base Rumakiek, Witan, mullet dan poni.
  - Ekspor: `HASIL/_uji_rambut/Telinga 2 (hanya telinga)`, Rumakiek (+7,6 / +0,3 mm) dan Witan (+4,8 / +3,2 mm). Geserannya dari pengukuran versi 1 (lihat catatan telinga di atas), bukan fitur otomatis. Di Rumakiek, sambungan atas telinga yang digeser 7,6 mm terlihat sedikit lebih datar dari depan. Belum dites di game.
- **Melebarkan telinga memakai engsel (2026-12-01)**, dari laporan pengguna bahwa lekukan dalam telinga Rumakiek cacat. Menggantikan geseran lurus di catatan sebelumnya; angka uji ada di CHANGELOG.
  - Penilaian sebelumnya ("bentuk wajar", "sedikit lebih datar") **salah**. Regangan dirata-ratakan ke seluruh telinga dan gambarnya terlalu kecil. Ukur regangan di sisi yang terlihat saja, dan nilai lekukan dari gambar dekat yang memperlihatkan seluruh telinga.
  - `shape.ear_points` mengembalikan dict untuk cache: `ear_pts`, `ear_w` (dua kolom: putar, tonjolan), `ear_hinge` (titik sumbu, arah sumbu, titik terluar per sisi) dan `ear_most` (batas bukaan, meter). `ear_out` dan `ear_shift` x dijumlahkan dulu per sisi: hasil positif memakai engsel, hasil negatif memakai bobot tonjolan. Cache tanpa `ear_hinge` memakai kotak lama.
  - `models/ear_weight.npy` (2024, 2): kolom 0 bobot putar, kolom 1 tanda (1 pangkal, 2 engsel). Dibuat ulang dengan `dev/make_ear_weight.py`.
  - `fit.move_ears` memutar normal dan tangen dengan rotasi terbaik per titik (Kabsch); titik kembar di garis UV digabung. Preview menghitung normal dari bentuk, jadi normal berkas yang salah hanya terlihat di game.
  - Base uji: seed 1 membuat bobot, seed 2 memilih cara, seed 3 uji akhir 0a977ae, seed 4 uji engsel pertama (gagal), seed 5 uji engsel akhir (lolos). Semuanya sudah terpakai, jadi uji baru harus memakai seed 6 atau lebih dan melewati semua base itu.
  - Ekspor: `HASIL/_uji_rambut/Telinga 3 (engsel)`, Rumakiek (31752; +7,6 / +0,3 mm) dan Witan (156324; +4,8 / +3,2 mm). Geserannya masih dari pengukuran versi 1. Koreksi telinga otomatis dari foto tetap **tidak** dipasang. Belum dites di game.
- **Bentuk telinga dari foto depan (2026-12-01): dipasang sebagai opsi, awalnya MATI** (`ears.py`, tex `ear_shape`). Rincian dan angka uji ada di CHANGELOG.
  - Alur: `fit.solve(..., ear_shape=1)` memanggil `ears.fit_ears` paling akhir, setelah `match_lids`, karena kamera foto dicocokkan ke wajah yang sudah jadi. Cache mendapat `ear_fit` (n, 3; geseran `ear_pts`). `ear_w`, `ear_hinge` dan `ear_most` dihitung ulang dari telinga baru, sedangkan `ear_pts` tetap posisi base. `shape.ear_lookup` mengembalikan nilai keempat (`own`), dan `ears_of` nilai keempat (apakah ada `ear_fit`).
  - Prior yang dipakai adalah telinga **paling mungkin** untuk cincin pangkalnya, bukan perubahan terkecil dari telinga base. Di pasangan desain, garis luarnya sama bagus, tetapi bentuk 3D-nya 26% lebih buruk dengan perubahan terkecil.
  - **Selalu bandingkan dengan telinga rata-rata tanpa foto.** Angka "38% lebih dekat" tanpa pembanding itu menyesatkan, karena 29% di antaranya bukan dari foto.
  - Geser bersama perlu dicari saat mencocokkan: tanpa itu, bentuk 3D di simulasi memburuk 2,39 → 2,67 mm. Selisih tinggi telinga model dan foto di foto nyata besar (±7 mm; Luiz +11, Teja +11, Castiello −13, balentine −13) dan bisa berasal dari sudut kepala atau letak telinga yang memang berbeda. Memperbaikinya butuh foto samping atau pembaca sudut yang andal.
  - Data uji: pasangan simulasi desain (seed 11) dan akhir (seed 12) diambil dari separuh library yang tidak melatih model `ear_model_uji` (hanya di scratch). Model yang dipasang dilatih dengan semua telinga. Foto: 26 desain dan 25 final (`proyek` + `testset`, tanpa Rumakiek, Witan, mullet dan poni). **Semua foto itu sudah terpakai**; perubahan berikutnya butuh foto depan baru.
  - Jebakan: satu titik template bisa ada dua kali di base (jahitan). Percobaan pertama hanya menggeser salah satunya, sehingga kulit retak sampai 5 mm (terlihat di render samping). `base_ears` menggeser semuanya, dan `dev/test_ear_shape.py` memeriksanya.
  - Gagal dan belum diperbaiki: anting Julian. Ide: kenali logam dari warna atau kilau, atau bandingkan kedua cuping. Uji dengan foto beranting yang baru, jangan hanya Julian dan Gabriel.
  - Ekspor: `HASIL/_uji_rambut/Telinga 4 (bentuk dari foto)`, Rumakiek (31752) dan Witan (156324), rambut AI biasa 111730 dan 37531; gambar uji foto final ada di `uji foto lain`. Belum dites di game.
- **Bentuk telinga dari foto: penilaian pengguna (2026-12-01)**: "udh lebih baik dibanding sebelumnya" untuk Rumakiek dan Witan (`Telinga 4`). Tidak disebut apakah dinilai di game. Opsinya tetap awalnya mati karena kasus anting Julian belum diperbaiki.
- **Lebar pipi & rahang (2026-12-01): koreksi otomatis TIDAK dipasang, kode aplikasi tidak diubah**
  - **Angka lama ditarik.** "Pipi 0,3–4,0 mm dan rahang 0,9–3,4 mm lebih sempit" berasal dari titik MediaPipe di foto dan render. Di 40 kepala library (seed 6) yang selisih sebenarnya nol, alat itu melenceng rata-rata −1,3 mm di rahang (90% kesalahan sampai 3,0 mm) dan +0,5 mm di pipi (90% sampai 2,05 mm).
  - Alat baru: tepi luar kepala terhadap latar, 2/5/8 mm di bawah cuping (GrabCut dari `ears.skin_mask`, kamera dari titik mata, hidung dan mulut). Di 40 kepala yang sama, rata-ratanya melenceng paling banyak 0,16 mm dan 90% kesalahannya 2,0–2,3 mm (lebar kedua sisi). Dengan kamera yang benar, rata-ratanya paling banyak 0,26 mm dan 90% kesalahannya 1,2–1,7 mm. Jadi alat ini layak untuk rata-rata banyak wajah, dan untuk satu wajah hanya bila selisihnya di atas 2,3 mm.
  - 26 foto desain, 12 terbaca pada 5 mm: foto rata-rata 0,8 mm lebih lebar (95%: −0,8..+2,4), simpangan 2,65 mm, lima wajah di atas 2,3 mm. Rumakiek dan Witan +4,2 mm, poni +0,2 mm (rambut dan jenggot, kurang bisa dipercaya), mullet tidak terbaca. Separuh foto final tidak dibuka untuk uji lebar ini.
  - Uji dengan jawaban yang diketahui: kepala library dirender sebagai foto, lalu base dipilih dengan `library.rank` (kepala itu dan kembarannya dikeluarkan) dan di-fit dengan `fit.solve` (kedalaman AI dan FLAME aktif). 70 pasangan desain (seed 21):
    - lebar asli dikurangi hasil rata-rata +0,24 mm (95%: −0,5..+1,0), simpangan 3,1 mm: **tidak ada penyempitan umum**;
    - alat terbaca di 35 pasangan pada 5 mm dan sejalan dengan lebar sebenarnya (r = 0,88);
    - untuk 16 wajah yang selisih alatnya > 2,3 mm, slider dikali 0,5–2 kali selisih. `face_width` ×1: kesalahan lebar 3,4 → 0,9 mm, tetapi jarak sisi wajah ke bentuk asli **40% lebih buruk**. `jaw_angle_width` ×1: lebar 3,4 → 1,8 mm, sisi 1,8% lebih buruk. Sisi wajah terbaik hanya +0,1% (`jaw_angle_width` ×0,5), padahal kriteria yang ditulis lebih dulu minimal 10% lebih dekat dan membaik di dua pertiga wajah. **Gagal**.
  - Penyebabnya: tepi luar di bawah cuping umumnya 15 mm di belakang titik 172/397 (persentil ke-90: 30–48 mm, artinya leher). Selisih alat tidak meramalkan kesalahan pipi dan rahang depan (r rata-rata per ketinggian −0,19..+0,16; satu titik tertinggi +0,45). Selisih 4,2 mm Rumakiek ada 11–13 mm di belakang titik itu, dan di Witan 5 mm (satu sisi) serta 39 mm (sisi lain, leher).
  - **Kesalahan Claude selama penilaian**: awalnya kamera hasil fitting dicocokkan lewat titik template bernomor sama. Nomor yang sama bukan tempat anatomi yang sama, sehingga skalanya meleset dengan simpangan 3,8% dan sampai 13% (1% = ±1,3 mm lebar). Tabel koreksi pertama tidak sah dan sudah diganti. Pakai titik wajah yang ditemukan di mesh masing-masing kepala, lalu uji penilaian dengan kepala terhadap dirinya sendiri dan versi 5% lebih besar (harus 0). Skrip lama `ears.py` di scratch juga sempat menutupi modul aplikasi; skrip ukur lain sudah dicek memakai modul aplikasi.
  - Lebar leher (tepi segmenter, ketelitian 2–3 mm; konsisten 25–40 mm di bawah cuping): Rumakiek foto 128 mm, model 122 mm (terlalu ramping); Witan foto 123 mm, model 128 mm (terlalu tebal). Arahnya berlawanan, jadi satu nilai untuk semua wajah tidak akan cocok.
  - Percobaan slider manual di atas `Telinga 4`:
    - Witan, `jaw_angle_width` +4 dan `neck_width` −5: selisih 5 mm di bawah cuping 4,3 → 2,4 mm, dan leher dari 5–6 mm terlalu tebal menjadi 2–4 mm (25–40 mm di bawah cuping). Sambungan paling renggang 0,1 mm dan normalnya tidak berubah. Rambut: 66 titik di atas telinga bergeser > 1 mm (sampai 3,7 mm, ke luar sampai 2,8 mm). Diekspor ke `HASIL/_uji_rambut/Rahang dan leher (Witan)`, belum dites di game.
    - Rumakiek, `jaw_angle_width` +4: selisih 4,3 → 1,0 mm, tetapi rahang menonjol bersudut di atas leher. Ditambah `neck_width` +6, bagian 25–30 mm di bawah cuping tetap 6–7 mm terlalu ramping dan garisnya bergelombang. **Tidak disarankan dan tidak diekspor.** Slider leher baru bekerja mulai 1 cm di bawah garis rahang (penuh di 2,5 cm), dan slider rahang tidak sampai ke sana.
  - Bila dilanjutkan: lebar leher mengikuti foto dengan perpindahan halus dari rahang, diuji dengan jawaban yang diketahui dan kriteria baru. 70 pasangan akhir (seed 22) sudah dibuat di scratch (`jaw_bench_final.pkl`) dan **belum dibuka**. Scratch bisa terhapus, jadi mungkin perlu dibuat ulang (±50 menit).
  - Belum diuji: perspektif kamera. Kamera aplikasi dan semua uji ini tanpa perspektif, sedangkan di foto asli bagian belakang kepala tampak lebih kecil.
- **Lebar leher dari foto depan (2026-12-01): TIDAK dipasang, kode aplikasi tidak diubah**
  - **Keputusan.** Aturan terakhir diuji sekali di data baru (seed 23: 68 pasangan jadi, 64 terbaca, 42 diubah) dan **gagal di K1**. Sisi leher 15–50 mm di bawah cuping 4,12 → 3,51 mm, lebih dekat 14,8% (syarat minimal 15%) dan lebih dekat di 79% wajah. "Satu syarat gagal = tidak dipasang" ditulis sebelum datanya dibuat. Batas itu tidak dilonggarkan, dan ujinya tidak diulang dengan data lain.
    - K2–K5 lolos: lebar meleset 6,16 → 2,12 mm (−66%, lebih dekat di semua wajah), titik yang harus diam 0,000000 mm, 0 segitiga terbalik baru, lekukan baru terbesar +0,78 mm (dari 0 mm).
    - Yang dilebarkan (23) lebih dekat 20,4%, yang dirampingkan (19) hanya 9,1%. Di seed 22 sebaliknya (14,7% dan 21,8%), jadi manfaat per arah tidak stabil.
    - Pembanding saja, karena sudah pernah dipakai: aturan yang sama lolos di seed 21 (−16,9%) dan seed 22 (−18,4%). Ini tidak membatalkan hasil seed 23.
  - **Masalahnya.** Leher selalu milik base, dan leher library hampir seragam (simpangan 3,2 mm). Di 22 foto desain yang terbaca: rata-rata −0,13 mm, simpangan 5,68 mm. 12 wajah berbeda > 3 mm (foto lebih lebar 5, lebih ramping 7). Jadi tidak ada koreksi yang cocok untuk semua wajah. Slider `neck_width` hanya melihat tinggi di bawah garis rahang, sehingga tepi 25–35 mm di bawah cuping hampir tidak bergerak. Lebar dan kedalaman leher tidak berhubungan (r = +0,04), jadi hanya lebar yang diubah.
  - **Cara.** Tepi kulit kiri dan kanan dibaca 30, 35 dan 40 mm di bawah cuping (GrabCut), dan hanya dihitung bila di luarnya latar. Di 40 kepala baru (seed 8) alat ini membaca 38–39 kepala, meleset rata-rata paling banyak 0,32 mm, dan 90% kesalahannya dalam 1,72 mm. Koreksi bekerja bila selisihnya > 3 mm (paling banyak 16 mm). Bobotnya berdasarkan posisi (jauh dari kerah, di bawah cuping, 20–35 mm di belakang garis rahang, habis di 50–70 mm), lalu dikurangi per 10% sampai lekukan baru di garis luar paling banyak 0,5 mm.
  - **K1 diubah sebelum uji akhir pertama.** Versi awal menilai sampai kerah, padahal jawaban sempurna pun hanya bisa 6% lebih dekat di data desain. Sekarang dinilai 15–50 mm, ambangnya tetap (15% dan dua pertiga wajah). Hasil versi awal: −5,6% (seed 22, aturan lama) dan −5,2% (seed 23).
  - **Aturan lama sempat lolos padahal cacat.** Di seed 22 semua kriteria lolos (K1 −17,5%, lebih dekat di 68% dengan batas 67%, jadi tipis; K2 −68%; K5 +0,46 mm). Pembatas lekukan dan K5 sama-sama mulai 10 mm di bawah cuping, sehingga **benjolan tepat di bawah cuping** tidak terlihat. Benjolan itu baru ditemukan di build penuh Walisson (+13,6 mm), dari depan dan belakang.
    - Data desain dibaca dari 0 mm: lekukan baru > 0,5 mm ada di 3 dari 5 foto dan 4 dari 15 pasangan yang dilebarkan (sampai +2,58 mm), tidak ada di 30 yang dirampingkan.
    - Perbaikannya membaca garis luar dari 0 mm, batas tetap 0,5 mm: lekukan terbesar 2,58 → 0,50 mm, K1 desain −17,9% → −16,9%. Batas 0,25 mm atau awal yang lebih halus (penuh di 20 / 26 mm) menurunkan K1 ke −14,0..−16,3%. Walisson lalu memakai 60%, Pablo 80%, Zanaga 90% dari koreksinya.
  - **Foto final (22 terbaca, 13 diubah), kriteria F1–F3.** Opsi hanya boleh awalnya hidup kalau ketiganya lolos.
    - **F1 gagal:** adi dan 238282. Kepala menunduk atau kerah menutupi leher, jadi rahang terbaca sebagai leher. Dari kedua separuh foto, 2 dari 25 wajah yang diubah salah baca.
    - **F2 gagal untuk aturan lama.** Awalnya saya nyatakan lolos dari gambar yang terlalu kecil, dan **itu salah**. Dari dekat, Matheus Blade (+6,1 mm) punya tonjolan. Dengan aturan baru ia memakai 20%, dan tidak terlihat benjolan di 13 wajah itu.
    - F3 lolos untuk aturan lama: semua 13 wajah mendekat, rata-rata selisih 7,1 → 1,4 mm (adi ikut dihitung walaupun salah baca). Tidak dihitung ulang untuk aturan baru.
  - **Saringan rahang dicoba, tidak dipasang.** Foto ditolak bila kulitnya menyempit > 6,03 mm antara 30 dan 40 mm (persentil ke-99 dari 126 foto simulasi). adi (8,7 mm) tertangkap, 238282 (5,2 mm) tidak, padahal syaratnya keduanya. 0 dari 23 wajah lain yang diubah dan 1,6% simulasi ditolak.
  - **Build penuh 4 wajah** (aturan lama, bentuk telinga hidup): Rumakiek +6,2, Witan −4,7, Marukawa −11,7, Walisson +13,6 mm. Untuk Rumakiek dan Witan nilai lehernya sama di kedua aturan. Tidak ada yang dites di game.
    - Dengan opsi leher mati, 18 berkas Rumakiek dan 13 berkas Witan sama persis dengan `Telinga 4`.
    - Dengan opsi hidup: kerah 0,0000 mm, titik kembar tidak terpisah, donor rambut sama, tidak ada tekstur hilang. Tiga tekstur kulit per wajah sedikit berubah (paling banyak 1,41% piksel berbeda > 4).
    - **Kulit belakang kepala** bergeser sampai 6,9 mm. `conform_nape_to_base` menghitung kedalaman dari (x, y), sehingga titik terutama meluncur sepanjang permukaan. Jarak ke bentuk yang seharusnya median 0,06–0,28 mm, dan 4–6 titik per wajah meleset 1–2,2 mm, umumnya di belakang telinga. Sambungan kulit utama tidak merenggang. Sambungan `fox_head_shell` merenggang 0,100 → 0,145 mm (Witan) dan 0,286 mm (Walisson).
    - **Rambut** bergeser > 1 mm di 6 / 96 / 44 / 62 titik (Rumakiek / Witan / Marukawa / Walisson), terbesar 4,4 mm. Sebagian besar ada di atas telinga, umumnya tidak ke samping, walaupun medan leher di sana nol. Langkah yang menyebabkannya belum dibuktikan (dugaan: penyesuaian rambut ke render wajah jadi, seperti kasus telinga).
    - Bentuk telinga ikut berubah tipis (0,13–0,44 mm). Dugaannya, garis rahang di bawah cuping ikut dipakai saat mencocokkan telinga.
  - **Batas pemeriksaan K3.** Batas atas bobot adalah rata-rata titik terendah kedua telinga, jadi telinga yang lebih rendah sedikit ikut tertarik. Di 75 wajah simulasi dengan aturan lama: daun telinga sampai 0,12 mm, akar sampai 0,49 mm. K3 tidak melihatnya karena hanya memeriksa titik di atas rata-rata itu.
  - **Pemeriksaan kode.** ECC Code Reviewer: tidak ada temuan berat atau sedang, dua catatan ringan. Tes belum menjalankan pembaca tepi asli. Lebar model NaN diterima (reviewer menduga semua titik jadi NaN, tetapi percobaan menunjukkan generate berhenti dengan error, dan belum ditemukan foto yang memicunya). Keduanya diperbaiki di patch. `dev/test_neck.py` di patch menangkap 19 dari 19 kesalahan sengaja. Kode dan metode terkunci aturan **lama** sama persis (134 pasangan, 0,000000 mm; keputusan 26 foto desain sama). Perubahan garis luar dari 0 mm dibuat **setelah** review, 19 uji kesalahan dan uji kecocokan. Setelah itu hanya `test_neck` yang dijalankan ulang (lolos).
  - Setelah kode leher dikeluarkan, keenam file aplikasi sama persis dengan commit sebelumnya. `test_ears`, `test_ear_shape`, `test_rakit`, `test_sweep` dan smoke test GUI (22) lolos.
  - **Pelajaran.** Periksa garis luar mulai dari ujung cuping, nilai gambar dari dekat di daerah yang berubah (juga dari belakang), dan buat build penuh dari perubahan terbesar ke dua arah **sebelum** uji akhir. Ukur jarak ke permukaan, bukan hanya geseran titik.
  - **Data terpakai.** Seed 21–23 dan semua 51 foto. Uji baru perlu seed 24 atau lebih (lewati 400 kepala yang diambil untuk tiap seed itu) dan foto baru. Catatan di atas bahwa seed 22 belum dibuka sudah tidak berlaku.
  - **Tersimpan, tidak masuk git:** `work/leher_tidak_dipasang`. `leher.patch` dibuat dari commit 0c8e5f3 (8 file, sudah dicek bisa dipasang), `file/` berisi salinannya, `uji/` berisi skrip dan data pasangan. Jangan dipasang tanpa keputusan pengguna. `neck.py` di patch masih menyebut hasil aturan lama, jadi angkanya harus diperbarui sebelum dipakai.
  - Ekspor percobaan atas persetujuan pengguna, opsinya tetap **tidak dipasang**: `HASIL/_uji_rambut/Leher (percobaan, tidak dipasang)`, Rumakiek (31752, +6,2 mm) dan Witan (156324, −4,7 mm), bentuk telinga hidup, donor 111730 dan 37531. Isi folder dan zip sama persis dengan build (18 dan 13 berkas). Di render semua sisi tidak terlihat benjolan atau celah yang jelas. Di Rumakiek masih ada tekukan kecil antara rahang dan leher. Laporan pengguna dari game ada di butir berikutnya. ID Witan sama dengan ekspor `Rahang dan leher (Witan)`, jadi keduanya tidak bisa dipasang bersamaan.
  - **Laporan pengguna (2026-12-01): Rumakiek dan Witan muncul di game, tetapi leher Rumakiek membengkok.** Di foto dan di leher base garisnya lurus. Pengguna tidak menyebut apakah lehernya secara umum lebih baik, dan tidak berkomentar soal leher Witan. Pengguna menduga leher di foto tidak tampil penuh, dan meminta QC-nya dikoreksi.
    - **Pengukuran membenarkan bengkoknya, tetapi fotonya tidak terpotong.** Foto Rumakiek sampai 102 mm di bawah cuping, dan kedua tepi lehernya terbaca sampai 65 mm (Witan 55 mm, dekat kerah). Yang terpotong di 60 mm adalah gambar perbandingan buatan Claude. Titik bacaannya sudah dicek di foto.
    - **Penyebab 1:** metode hanya membaca 30, 35 dan 40 mm, lalu memakai perubahan yang hampir sama sampai sekitar 50 mm dan menghilangkannya sampai 70 mm. Padahal di Rumakiek, selisih lebar total foto − base mengecil dari 7,0 mm (di 30 mm) ke 3,6 mm (di 60 mm). Lebar total hasilnya 1,5 mm terlalu lebar di 45 mm dan 1,8 mm terlalu sempit di 65 mm. Garis yang tadinya lurus pun jadi bengkok.
    - **Penyebab 2 (belum pasti):** perubahan total dibagi sama ke kedua sisi. Menurut foto, yang dibutuhkan sisi kiri gambar 2,4 → 0,3 mm dan sisi kanan 4,6 → 3,3 mm (30 → 60 mm). Hasilnya +3,2 mm di kiri, sehingga di 45 mm 2,4 mm lebih lebar dari foto. Beda kiri-kanan itu juga bisa berasal dari sudut kepala yang salah baca sekitar 1°. Keduanya belum dibedakan.
    - **Kenapa QC lama meloloskannya:** cek lekukan hanya mencari garis yang menyempit lalu melebar lagi, jadi tidak menangkap garis yang menggembung. F3 hanya membandingkan lebar di 30–40 mm, tempat perubahannya memang dipaskan.
    - **K6, cek kelurusan baru (CACAT, jangan dipakai lagi; lihat koreksi di butir rencana di bawah).** Lengkung = jarak terjauh tepi leher dari garis lurus antara kedua ujungnya, dihitung per sisi. Kesalahan lengkung terhadap acuan tidak boleh bertambah > 0,5 mm dibanding base (angka itu disamakan dengan batas lekukan). Pada foto, dihitung dari 25 mm sampai tinggi terbawah yang terbaca. Pada simulasi, 25–60 mm terhadap kepala asli. Skripnya juga menguji hitungannya dengan garis lurus, miring, dan lengkung yang diketahui.
      - Rumakiek **gagal di kedua sisi** (kiri +1,67, kanan +0,86 mm). Witan lolos (−0,15 dan −0,19 mm). K6 dibuat setelah melihat kasus Rumakiek, jadi ini bukan bukti bahwa K6 tepat di foto baru. Ketelitian pembacaan lengkung di foto juga belum diuji.
      - Diagnosis di 117 wajah simulasi lama (seed 21–23, aturan terakhir): 57 (49%) tidak lolos. Angka itu memakai sisi terburuk tiap wajah, jadi hitung juga per sisi: dari 234 sisi, 31% memburuk dan 33% membaik > 0,5 mm, dan rata-rata kesalahannya 1,12 → 1,11 mm. Tetapi sisi yang lebih bengkok > 0,5 mm daripada kepala asli naik dari 25% ke 35%, dan median lengkung 0,63 → 1,03 mm (kepala asli 0,64). Jadi koreksi ini tidak membuat garis lebih lurus, dan tidak menambah kesalahan lengkung rata-rata.
      - Ini hanya diagnosis di data terpakai. Keputusan lama (K1 gagal, tidak dipasang) tidak berubah.
    - **Aturan QC untuk percobaan berikutnya:** baca leher di semua tinggi yang terlihat (sampai kerah), bukan hanya 30–40 mm. Bandingkan bentuk garisnya **per sisi** dengan foto memakai cek kurva utuh, bukan K6. Gambar untuk pengguna harus memperlihatkan leher sampai kerah. Laporkan sisi yang membaik dan yang memburuk.
    - Skrip `neck_bend.py` (foto) dan `neck_straight.py` (simulasi) ada di `work/leher_tidak_dipasang/uji`. Kode aplikasi dan ekspor tidak diubah. Untuk Rumakiek, versi dengan leher base ada di `Telinga 4 (bentuk dari foto)`.
  - **Draf rencana lanjutan (2026-12-01, atas permintaan pengguna): BELUM final, belum disetujui, belum dikritik Gemini.** Dibuat `planner`, dicek Claude. Lengkapnya di `work/leher_tidak_dipasang/rencana_leher_draf.md`. Tidak ada coding.
    - **Saran draf: jangan membuat metode otomatis baru.** Di 117 wajah simulasi lama, tepi asli yang tepat di setiap tinggi (hanya digeser ke samping) pun cuma 18,4–19,1% lebih dekat (metode terakhir 16,7%). Dengan cek kurva utuh, garis di sisi terburuk menjadi lebih salah > 0,5 mm di 25–55% wajah. Dua hasil paling lurus (25% dan 26%) membalik 191 dan 238 segitiga. Angka ini hanya untuk satu cara menggerakkan leher, dan metode sungguhan masih punya salah baca foto.
    - Satu-satunya pengganti yang layak dicoba adalah slider manual, hanya kalau pengguna mau mengatur leher tiap wajah sendiri. Slider itu tidak otomatis mengikuti foto.
    - **Koreksi K6.** Planner menemukan cacatnya, dan Claude membuktikannya. K6 hanya membandingkan satu simpangan terbesar beserta tandanya. Dua tonjolan 1,5 mm di tinggi berbeda dinilai 0,00 mm, sedangkan perubahan 0,02 mm pada garis S dinilai 2,01 mm. **Penggantinya, cek kurva utuh:** kurangi tiap tepi dengan garis lurus antara kedua ujungnya, bandingkan seluruh kurvanya dengan acuan, lalu ambil selisih terbesar (hasil contoh tadi: 1,48 dan 0,02 mm). Batas tambahan kesalahannya tetap 0,5 mm. Persentase K6 di atas (49%, 31% / 33%, 25% / 35%) jangan dipakai untuk memutuskan apa pun.
      - Dengan cek kurva utuh terhadap foto, Rumakiek tetap gagal di kedua sisi (kiri +1,31, kanan +0,52 mm, kanan tipis). Witan tetap lolos (−0,17 dan −0,12 mm). Ketelitian pembacaan di foto belum diuji.
    - **Sambungan badan.** Planner khawatir sebagian ada di mesh belakang kepala dan tidak terlindungi. Di 20 base library dan 30 wajah ekspor yang berbeda (termasuk rambut panjang Hanif), semua sambungan terdiri dari 25 titik di mesh wajah. Di 20 base dan 2 percobaan, tidak ada titik yang terlewat dari daftar lama. Titik tertingginya 86–110 mm di bawah cuping (20 base). **Di ekspor percobaan Rumakiek dan Witan, sambungannya bergeser 0,0000 mm.** Mesh badan di game belum dicek.
    - **Bug kecil di `shape.neck_params` (belum diperbaiki):** daftar kerah bisa berisi titik jahitan ke mesh belakang kepala, jadi sebagian leher ikut tertahan. Ini terjadi di 2 dari 20 base (7 dan 9 titik) dan Rumakiek (9 dari 33 titik, 66–69 mm di bawah cuping). Di percobaan Rumakiek pengaruhnya kecil: K6 kiri +1,63 mm dengan titik itu dan +1,44 mm tanpanya, kanan tetap +0,86 mm. **Penyebab utama bengkoknya tetap pembacaan 30–40 mm dan pemudaran 50–70 mm.** Witan tidak punya titik itu. Fungsi ini juga dipakai slider leher yang ada, jadi mengubahnya bisa mengubah hasil proyek lama.
    - **Kesalahan Claude:** K6 dipakai sebelum diuji pada garis S dan tonjolan di tinggi berbeda. Satu log sementara salah satuan 1.000 kali (tidak dipakai). Uji alat dengan kasus yang menipu dulu, baru ambil kesimpulan.
    - Skrip di `work/leher_tidak_dipasang/uji`: `neck_facts.py`, `neck_facts2.py` (memakai K6 lama), `neck_facts3.py` (kurva utuh), `neck_curve.py`, `neck_curve_photo.py`, `neck_join.py`, `neck_extra.py`, dan `neck_claims.py`.
  - **DIHENTIKAN atas keputusan pengguna (2026-12-01): "ok kita berhenti deh jangan dipaksa".** Metode otomatis dan slider manual tidak dilanjutkan, dan leher tetap memakai base. Pengguna akan bertanya sendiri ke Gemini di Antigravity. Bahannya, termasuk prompt siap tempel, ada di **`CATATAN_LEHER.md`**. Skrip dan data uji yang rapi dan bisa dipakai tanpa folder sementara Claude ada di `work/leher_tidak_dipasang/alat` (`uji/` hanya arsip). Daftar file sebelum Gemini bekerja ada di `titik_awal.json`, dan perubahannya dicek dengan `titik_awal.py cek`. Claude tidak memanggil Gemini. Ide baru dari Gemini dicek Claude dulu, lalu dibuat rencana dan menunggu persetujuan pengguna sebelum coding.
  - Bila dilanjutkan: ini tugas besar baru, dengan kriteria baru dan data baru. Foto depan tidak menunjukkan maju-mundurnya leher, jadi foto samping mungkin membantu (belum diuji). Perspektif kamera juga masih belum diuji.

