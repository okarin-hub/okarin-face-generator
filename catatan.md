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
- `dev/smoke_gui.py`: 17 pemeriksaan GUI tanpa layar.

**Angka terakhir** (QC ke-4, 2026-11-24, setelah semua perbaikan; lembar di `dev/testset/hasil/lembar_20261124_220052.jpg` dan `lembar_arema_20261124_221735.jpg`):
- **Bentuk:**
  - set uji: rata-rata 1,61%, dengan 11 baik (<1,5), 2 cukup, 3 kurang;
  - Arema: rata-rata 1,15%, dengan 6 dari 8 baik.
  - Yang kurang: 238282 dan 635336, yang tersenyum lebar (mulut ditutup otomatis), serta 6cb9ed81 (3,9; kedalaman AI dibuang di foto ini, rambut menutupi alis).
- **Rambut:** donor benar di #1 pada 6–8 dari 16–17 foto. Ini titik terlemah.
- **Jenggot:** bacaan jenggot cocok dengan label kecuali stubble tipis (terbaca klimis) dan kumis + dagu tipis (terbaca kambing).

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
