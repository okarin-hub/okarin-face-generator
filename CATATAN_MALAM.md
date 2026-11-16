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

## Tahap 3 — Sculpt

**Status:** selesai, dicek tanpa layar (`dev\sculpt_check.py work 185200`). **Belum dicoba dengan mouse.**
- Titik yang bisa digerakkan tampil (biru), yang kena kuas pink, sisi simetri oranye.
- Kuas Geser / Haluskan / Kembungkan (Shift = kempiskan); Simetri kiri-kanan; Sasaran rambut / jenggot 3D / semua;
  Ctrl+Z.
- Hasil cek: grab 9,9 mm, undo ok, simetri 216 titik pasangan, inflate 1,3 mm, haluskan menurunkan lonjakan
  terbesar antar-titik 9,9 → 7,4 mm, Ctrl+Z ok.

**Yang perlu kamu cek:** tab 03 → Rambut → Sculpt: aktifkan, lihat titiknya, coba tiap kuas & simetri,
TERAPKAN, lalu cek di game.
