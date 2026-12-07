# Catatan progres: bahan untuk Gemini di Antigravity

**Posisi per 2026-12-07.**
- **Branch:** `v2-ai`.
- **Commit terakhir:** `aa764ad` (D8).
- **Belum di-push:** 19 commit, dari `f82d514` (Tahap A) sampai `aa764ad`. `origin/v2-ai` masih di `677e367` (tag `v1.1.0`).

Catatan ini adalah pintu masuk: bisa dibaca tanpa riwayat chat, dan rinciannya ada di `ROADMAP_V1_2_PROGRESS.md` (wajib dibaca sebelum mengubah kode) dan `CHANGELOG.md` (bagian "Belum dirilis").

## Prompt siap tempel untuk Gemini

```text
Baca CATATAN_PROGRES_TAHAP_D.md sampai selesai, lalu ROADMAP_V1_2_PROGRESS.md (bagian atas berisi aturan wajib, lalu "Detail Tahap D"). Jawab dalam bahasa Indonesia yang mudah dipahami.

PENTING: jangan membuat, mengubah, atau menghapus file, dan jangan menjalankan build, tes, atau git, sebelum pengguna memintanya dengan jelas. Jangan mengirim foto atau data pengguna ke layanan lain. Jangan menyentuh folder proyek/, HASIL/, work/, Stok Baru/, D:\Games\..., atau file lembar_*.jpg.

Tugas pertama:
1. Ringkas posisi pengembangan dalam 10 poin paling banyak: apa yang selesai, apa yang menunggu penilaian pengguna di game, dan apa yang ditunda.
2. Sebutkan hal yang menurutmu tidak jelas atau saling bertentangan di catatan ini, dengan menunjuk file dan bagiannya.
3. Pisahkan yang kamu baca di file dari dugaanmu. Kalau file tidak bisa dibuka, katakan; jangan menebak isinya.
Lalu tunggu instruksi pengguna.
```

## 1. Aplikasinya
Okarin Face Generator membuat wajah PES 2021 dari foto: model 3D wajah (FMDL), tekstur kulit, rambut (AI Hybrid 3D / Rakit), jenggot, dan tape di lengan. Hasilnya folder wajah yang dipasang lewat Sider (`livecpk\...\face\real\<id>`). GUI-nya PySide6; pipeline berat ada di `fit.py`.

**File yang sering disentuh:**

| File | Isi |
|---|---|
| `fit.py` | pipeline utama |
| `texproj.py` | tekstur wajah; berisi juga pembersih telinga D8 |
| `hairsculpt.py`, `rakit.py` | rambut |
| `tape.py` | tape 2D di tekstur lengan |
| `fmdl.py`, `fpk.py`, `ftex.py` | format file PES |
| `gui.py`, `batch.py`, `viewport.py` | antarmuka |
| `lang.py` | teks Inggris |

## 2. Posisi tahap

| Tahap | Status |
|---|---|
| A: GPU DirectML | Selesai (`f82d514`) |
| B: face-parsing 512 px | Selesai (`6a84530`) |
| C: AI rambut + Multi-Sudut v2 | Ditutup 2026-12-04 **tanpa fitur baru**. Kedua target berhenti di gerbang ukur yang dikunci sebelumnya (lihat roadmap) |
| D: polesan v1.2.0 | **Sedang berjalan** (rincian di bawah) |

## 3. Tahap D per sub-tugas

| Sub-tugas | Status | Commit | Yang masih menunggu |
|---|---|---|---|
| D1 kunci ganda `lang.py` | Selesai | `ac4aa92` | — |
| D2 bug pilihan "Jenis rambut" dan "Panjang" | Selesai | `8cc5e88` | — |
| D3 thumbnail di daftar Penyimpanan | Selesai | `7b14eb5` | — |
| D5a Non-Rakit/Rakit di Inspektur Batch, reset Penuaan | Selesai | `dbf3400` | — |
| D6a exe memilih rambut sama dengan dev (onnxruntime 1.24.4) | Selesai | `248ecef`, `8648641`, `56362b8` | Build rilis final di akhir Tahap D, perlu persetujuan pengguna |
| D5b tombol Mirror di Inspektur Batch | Selesai (kode + uji) | `d4d09a2` | Penilaian 1 wajah di game |
| D5b-perapian: Mirror memberi lagi perapian "Kualitas tinggi" | Selesai | `cd5a3fb` | — |
| D8 "Bersihkan noda telinga base" (Tab 03, nilai awal mati) | Selesai (kode + uji) | `aa764ad` | Witan sudah dinilai: "Noda hilang, rapi". Menunggu 2 wajah lain |
| D7 sports tape | **Tape tetap seperti sekarang** (keputusan pengguna 2026-12-07) | — | Rencana 2D v2 belum dikerjakan; riset 3D di bagian 4 |
| D4 preset usia + pengatur Uban | Belum | — | Nilainya ditentukan pengguna |
| D6b DirectML di exe | Ditunda | — | — |
| D9 penuaan per zona | Ditunda | — | Menunggu D4 dinilai |

**Rencana D7 2D v2 yang sudah disetujui, tetapi belum dikoding:**
- `offset` (mm) di `tape._arm_masks` / `render_layer`;
- preset `sleeve` dan `elbow`;
- slider offset di Tab 04.

Pada offset 0, hasil harus sama byte dengan sebelumnya. Tanyakan dulu ke pengguna sebelum mengerjakannya.

## 4. Riset tape 3D (D7, 2026-12-07): untuk pengembangan nanti

**Pertanyaan pengguna:** tape sekarang 2D, dicat di tekstur lengan sehingga bercampur warna kulit. Apakah bisa dibuat 3D seperti mod PRDX di SP Football Life 2027?

**Mod PRDX tidak boleh dipakai.** Modelnya terenkripsi (`.enc`), dimuat DLL miliknya sendiri (`PES21_Hook.dll`) dengan file lisensi, dan berbayar. File-nya tidak dibuka dan tidak boleh didekripsi. Cara kerjanya: mengganti model `hand_l`/`hand_r`/`taping` per pemain lewat hook itu.

**Ide yang diuji:** menitipkan mesh tape di `face_high.fmdl` folder wajah, diikat ke tulang lengan menurut nama. Wajah memang sudah memakai tulang badan seperti `sk_chest` dan `dsk_clavicle_*`. Mesh tape dibuat dari kulit `arm.fmdl` milik game di zona pergelangan, didorong 3 mm keluar, lalu digabung dengan `fmdl.append_meshes`.

**Uji 1, wajah Dewangga 156317:** pita tape putih di lengan bawah kiri.
- **Hasil di game:** tape tergambar putih bersih, tetapi **melayang sekitar 40 cm di atas kepala**.
- **Artinya:** material dan petak tekstur jalan, tetapi ikatan ke lengan tidak.

**Uji 2:** 5 kubus berwarna, masing-masing 100% terikat ke satu tulang.

| Kubus | Tulang | Hasil di game |
|---|---|---|
| putih | `sk_head` | **Benar**: ±16 cm di depan wajah, sesuai rancangan |
| merah | `sk_chest` | **Benar**: ±10 cm di depan dada |
| hijau | `sk_upperarm_l` | Salah: di atas kepala, ±1 m di belakang pemain |
| biru | `sk_forearm_l` | Salah, sama seperti hijau |
| kuning | `sk_hand_l` | Salah, sama seperti hijau |

Ketiga kubus lengan tetap tersusun seperti rancangannya, tetapi terputar sebagai satu blok. Jadi mereka tidak mendapat gerakan lengan.

**Kesimpulan: model dari folder wajah hanya bisa mengikuti tulang kepala, leher, dan dada, tidak tulang lengan. Jalur tape 3D lewat folder wajah tertutup.**

Belum dicek: apakah kubus lengan ikut beranimasi. Posisinya sudah salah, jadi hasil itu tidak mengubah kesimpulan.

**Pilihan untuk nanti (belum diuji, jangan dianggap terbukti):**
1. **Wrist Taping bawaan game.** Pengguna menyalakannya per pemain di Edit → Strip Style. Tape-nya 3D dan ikut lengan, tetapi bentuk dan warnanya dari game. Aplikasi tidak mengatur ini.
2. **Slot model sarung tangan.** Model sarung tangan dimuat sebagai bagian tubuh, jadi seharusnya ikut lengan. Idenya, membuat "sarung tangan" yang isinya hanya tape. Yang belum diketahui:
   - apakah pemain non-kiper bisa diberi ID sarung tangan khusus lewat Sider;
   - bagaimana ID itu diatur per pemain;
   - apakah opsi sarung tangan harus menyala di game.

   Butuh riset dan uji di game.

**Data dan skrip:** semuanya ada di `G:\Penyimpanan\Okarin_TahapD\d7_spike\`, di luar repo.
- `W\156317`: hasil generate Dewangga.
- `UJI_TAPE3D\156317`: uji 1.
- `UJI_TULANG\156317`: uji 2.
- `skrip\`:
  - `spike_tape.py` dan `diag_bones.py`, dengan pemakaian `<folder wajah> <folder keluaran>`;
  - gambar rancangan dan screenshot game.

Tidak ada kode aplikasi yang berubah.

## 5. Yang menunggu pengguna
- **Penilaian di game:**
  - D5b: 1 wajah;
  - D8: 2 wajah lagi. Wajah 99201 tidak cocok, karena telinganya tertutup rambut.
- **D4:** nilai preset usia dan Uban.
- **Wajah Dewangga 156317 di game** masih wajah uji berkubus; pengguna mengembalikan cadangannya sendiri.
- **Push 19 commit:** belum diminta.
- **Folder uji di `G:\Penyimpanan\Okarin_TahapD`** (build_*, exe_gate_*, d5b_e2e, d7_spike, dan lainnya): boleh dihapus nanti, tetapi tanya dulu.
- **Build rilis final v1.2.0:** di akhir Tahap D. Ukurannya diukur dan disetujui pengguna sebelum diunggah.

## 6. Topik yang sengaja dihentikan atau dibekukan (jangan dibuka tanpa diminta)
- **Lebar leher dari foto:** dihentikan pengguna, lihat `CATATAN_LEHER.md`.
- **Koreksi otomatis lebar wajah:** diuji dan ditolak (2026-12-01).
- **Tekstur jenggot:** dibekukan di `6fc5371`.
- **AI Hair Mode 2 (hybrid Konami + sculpt):** dibekukan di `dfdac23`.
- **Tato kaki di Garuda:** Garuda mengabaikan tekstur dan model paha per pemain (sudah diuji).
- **Tahap C Target 1 dan 2:** berhenti di gerbang yang dikunci. `Stok Baru/` (34 foto) belum pernah dibuka, dan disimpan sebagai data uji segar.

## 7. Aturan kerja ringkas (lengkapnya di atas `ROADMAP_V1_2_PROGRESS.md`)
- **Folder pengguna:**
  - `proyek/`, `HASIL/`, `work/`, `D:\Games\...`, dan `lembar_*.jpg` hanya dibaca;
  - `Stok Baru/` tidak di-commit dan tidak dibuka;
  - uji dijalankan di folder sementara, dan data besar disimpan di `G:\Penyimpanan\...`.
- **GUI tanpa import berat:** `gui.py`, `batch.py`, `viewport.py`, `tex_editor.py`, `storage_mgr.py`, `tape.py`, `aging.py`, `ai_device.py`, `icons.py`, dan `lang.py` tidak boleh mengimpor `fit`, `beard`, `landmarks`, `mediapipe`, `matplotlib`, `torch`, atau `onnxruntime` di tingkat atas.
- **ONNX:** model FP32/FP16 lewat `ai_device.create_session(..., allow_gpu=True)`. INT8 `dinov2_small_q.onnx` wajib `allow_gpu=False`.
- **Sebelum setiap commit:** jalankan 3 verifikasi standar (perintahnya di akhir roadmap), lalu perbarui `ROADMAP_V1_2_PROGRESS.md` dan `CHANGELOG.md`.
- **Tugas besar:** rencana, lalu kritik, lalu **persetujuan pengguna**, baru dikoding dan direview. Tugas kecil yang tidak mengubah hasil wajah boleh langsung.
- **Unduh dan pasang paket** perlu izin pengguna.
- **Build rilis** dijalankan dari PowerShell, bukan Git Bash, supaya OpenSSL milik Git tidak ikut terbundel.
