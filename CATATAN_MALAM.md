# Catatan kerja malam (17 Nov 2026)

Kamu tidur, aku lanjut mengerjakan tahap-tahap dari audit sendiri. File ini diperbarui setiap kali satu bagian
selesai. Semua perubahan di-commit terpisah per bagian (lihat `git log`), jadi tiap bagian bisa dicek atau
dibatalkan sendiri-sendiri. **Tidak ada rilis / tag 0.1.3** sampai kamu cek di game.

Bagaimana memeriksa singkatnya:
- Buka dev GUI (`run_gui.bat`), coba fitur di bawah dengan ID 99999 atau pemain uji.
- Benchmark: `.venv\Scripts\python.exe dev\benchmark.py` (cepat, ±40 s) atau `... --render` (lembar kontak 16
  foto, ±6 menit) → hasil di `dev\testset\hasil\`.
- Smoke test GUI: `python dev\smoke_gui.py` (harus "8 ok", tanpa FAILED).

---

## Tahap 1 — Keandalan

**Status:** selesai (menunggu hasil render benchmark untuk memastikan pengaman tidak salah menolak).

1. **Penangkap error GUI** (`gui.install_error_report`): error tak tertangani → `work\gui_errors.log`, log bawah,
   dialog, dan langkah yang berjalan dihentikan. Dulu generate bisa macet diam-diam.
2. **Pengaman tekstur** (`fit.texture_ok`): lukisan jenggot, preset jenggot, pindah rambut ditolak bila mengubah
   >35% / 35% / 75% tekstur; log `WARNING texture stage ...`.
3. **Benchmark** `dev\benchmark.py` + set uji `dev\testset` (16 foto).
4. **Smoke test GUI** `dev\smoke_gui.py`: 8 pemeriksaan, semua lolos.

**Hasil benchmark awal (sebelum Tahap 2), jujur jelek:**
- Rambut: hit@1 4/16, hit@3 4/16, hit@10 5/16, MRR 0,273. Empat yang kena di posisi 1 adalah baris yang donornya
  kuusulkan dari kandidat ranking (jadi sedikit "curang"); donor pilihanmu sendiri hampir semua tidak masuk 40 besar.
- Jenggot (label kamu → yang terbaca): cocok di 9/16. Salah baca: cisse (jenggot dagu → klimis), p270039 (tipis →
  klimis), 6cb9ed81 (stubble → klimis), 16497807 (stubble + kumis → jenggot penuh), 238282 (kambing → penuh),
  701961 (hampir klimis → kambing), simon graves (stubble pirang + kumis → kambing).

## Tahap 2 — Perbaiki yang memburuk (dengan set uji sebagai hakim)

**Status:** selesai sebagian besar; lihat "yang tidak dikerjakan" di bawah.

1. **Pilihan Jenis rambut di tab 02** (*Otomatis* / *Lurus, bergelombang* / *Keriting, kepang, gimbal*): untuk foto
   yang jenis rambutnya terbaca salah. Contoh: foto gimbal 701961 dengan *Keriting* → donor gimbal 157041 di
   posisi 1. Cara pakai: pilih jenisnya lalu klik BUAT FACE OTOMATIS lagi.
2. **Ambang foto lurus 0,65 → 0,75**: benchmark MRR 0,274 → 0,334, hit@1 4 → 5 dari 16. Diuji juga leave-one-out
   (`dev\tune_rank.py`), angkanya sama → bukan sekadar menyetel ke 16 foto.
3. **Temuan penting**: bobot zona siluet & warna dicoba 384 kombinasi dan hampir tidak berpengaruh. Untuk 8 dari 16
   foto, donor pilihanmu ada di luar 60 besar dengan setelan apa pun. Siluet tampak depan memang tidak menangkap
   "gaya" yang kamu nilai mirip. Karena itu dibuat poin 4.
4. **Kategori donor di picker manual** (ide plople_; `donorstyle.py`): filter rambut *Botak / Cepak / Pendek /
   Sedang / Panjang / Keriting-kepang-gimbal* dan jenggot 3D *Tanpa / Kumis / Kambing / Pendek / Penuh / Panjang*,
   dengan tombol **Koreksi kategori…** (tersimpan di `library\donor_style_overrides.json`). Dicek pada 13 donor yang
   sudah kulihat render-nya: 10 benar (dua rambut sedang yang baru menutup telinga terbaca pendek, satu kepala botak
   berkartu terbaca pendek). Kategori dibangun otomatis saat **Bangun / perbarui library** (langkah baru), dan
   sudah kubangun untuk library-mu malam ini.
5. **Base jenggot 3D (tab 02) kini juga membawa tekstur jenggotnya** (ide plople_): dulu hanya kartu 3D.
   Uji: fotomu + base jenggot 100135 → jenggot penuh berbentuk milik 100135.
   **Bug yang sempat kubuat dan sudah kuperbaiki sebelum commit:** sebuah `import` di dalam fungsi membuat semua
   generate *tanpa* base jenggot gagal; tertangkap saat pengujian.

**Yang tidak dikerjakan / keputusan:**
- *Bawaan tekstur lama untuk pemain lama*: GUI memang tidak menyimpan slider per pemain, jadi tidak ada "pemain
  lama" yang bisa dikenali. Cukup dicatat di catatan rilis: untuk tampilan lama, setel *Hapus bayangan* dan
  *Kekuatan warna base* ke 0.
- *ID di `daftar.csv` yang tidak terpakai* (dari perubahanmu): 104979 & 104475 (78a0aab0) tidak ada di library;
  108941 (p270039), 115228 (nicola), 116224 (238282) UV-nya bukan template. Tidak kuubah; benchmark mengabaikannya.
- Bacaan jenggot foto masih salah di 7/16 foto (daftar di Tahap 1); belum kusentuh karena jenggot dinyatakan
  final dan perlu keputusanmu dulu.

## Tahap 3 — Sculpt

**Status:** selesai, dicek tanpa layar (`dev\sculpt_check.py work 185200`). **Belum dicoba dengan mouse.**
- Titik yang bisa digerakkan tampil (biru), yang kena kuas pink, sisi simetri oranye.
- Kuas Geser / Haluskan / Kembungkan (Shift = kempiskan); Simetri kiri-kanan; Sasaran rambut / jenggot 3D / semua;
  Ctrl+Z.
- Hasil cek: grab 9,9 mm, undo ok, simetri 216 titik pasangan, inflate 1,3 mm, haluskan menurunkan lonjakan
  terbesar antar-titik 9,9 → 7,4 mm, Ctrl+Z ok.

**Yang perlu kamu cek:** tab 03 → Rambut → Sculpt: aktifkan, lihat titiknya, coba tiap kuas & simetri,
TERAPKAN, lalu cek di game.

## Tahap 4 — Persiapan rilis 0.1.3-beta (TIDAK dirilis, menunggu kamu)

Belum ada tag, versi masih 0.1.2-beta di `version.py`. Sebelum rilis, tolong cek di game (build uji ID 99999 atau
pemain uji), lalu bilang "rilis 0.1.3" dan aku jalankan alur rilis seperti 0.1.2 (bump versi, pindahkan "Belum
dirilis" ke bagian 0.1.3, tag, build, uji exe).

Daftar cek di game:
1. **Sculpt**: rambut yang digeser / dihaluskan / dikembungkan, dengan dan tanpa simetri, lalu TERAPKAN → cek di game.
2. **Slider pelipis** (tab 03 → Rambut) menutup lukisan rambut di pelipis.
3. **Jenggot preset otomatis** (penuh: 185200; kambing: fotomu) dan **base jenggot 3D** (fotomu + 100135):
   bulu jenggot dari alpha tampil wajar di game.
4. **Warna kulit baru** (Kekuatan warna base 70%, Hapus bayangan 51%) di pencahayaan game.
5. **Rambut pilihan baru** (panjang diikat 39926, lurus 63677, gimbal 157041).

Untuk pengguna versi sebelumnya (nanti masuk catatan rilis):
- Warna kulit pemain yang dibuat ulang bisa sedikit bergeser (bawaan baru: warna base 70%, hapus bayangan 51%);
  untuk tampilan lama setel keduanya ke 0.
- Langkah baru di **Bangun / perbarui library**: kategori donor & preset jenggot (sekali, beberapa menit).

## Hasil akhir malam ini (benchmark dengan semua perubahan)

- Lembar kontak 16 foto: `dev\testset\hasil\lembar_20261117_011037.jpg` (foto kiri, hasil generate otomatis kanan,
  di bawahnya base / jenggot preset / rambut yang dipilih). Semua 16 generate sukses, **0 peringatan pengaman**.
- Rambut: hit@1 5/16, hit@3 5/16, hit@10 6/16, MRR 0,334 (awal malam 0,274).
- Bagus: gimbal 701961 → rambut gimbal otomatis; fotomu (adi) → rambut lurus sedang + kumis & jenggot dagu;
  nicola → cepak + jenggot lebat; 16497807 & 6cb9ed81 → rambut dengan bentuk yang mirip.
- Masih meleset (kandidat perbaikan berikutnya): rabiot & 635336 (rambut panjang disisir / diikat ke belakang)
  dapat rambut pendek; simon graves (pendek pirang) dapat rambut panjang; camarda (cepak) dapat rambut pendek
  bervolume. Untuk kasus seperti ini, pakai picker manual dengan filter kategori baru (mis. *Panjang*).
- Smoke test GUI: 9/9 lolos. Cek sculpt tanpa layar: lolos.
- Dev GUI sudah kubuka ulang dengan semua perubahan.

Daftar commit malam ini (lama → baru): `git log --oneline 0f67604..HEAD`.
