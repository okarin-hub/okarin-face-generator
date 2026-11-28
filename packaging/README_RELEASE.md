# Okarin Face Generator 1.0.2 — foto → face PES 2021

Membuat face pemain PES 2021 dari foto secara **offline**: memilih base yang paling mirip, membentuk wajah 3D mengikuti foto (1 foto depan maupun multi-sudut 2–4 foto), memproyeksikan tekstur resolusi tinggi dengan pori/normal 3D dan pencahayaan PBR, membentuk rambut dengan **AI Hair Hybrid 3D + Barber Skin-Fade**, hingga memasangnya ke game lewat Sider.

> **Rilis `v1.0.2`**: berjalan **100% offline** di CPU komputer Anda (foto tidak dikirim ke mana pun). Menghadirkan **percepatan pipeline ~3× lebih cepat** (*persistent worker* + batch paralel 2-worker), **Batch Generate Pro** dengan *Live 3D QC Inspector* & *Pop-out 3D*, **Studio Editor Pro** (*Before/After split-screen*, Undo/Redo 40-langkah terpadu, **Blender `.obj` Export/Import**, **Multi-Layer Photoshop Tab 04**, preset cahaya stadion Fox Engine *Studio/Siang/Malam*, **Two-Tone Ombre**, kontrol telinga/tengkuk, Multi-Sudut v2 opt-in), perbaikan anatomi *in-game* (tengkuk belakang, *occiput* bulat, mata ganda, bulu dagu halus), serta audit terjemahan Bahasa Inggris penuh.
> Face lama di game selalu dicadangkan (`<ID>.bak`) dan dapat dikembalikan kapan saja lewat tombol **Kembalikan backup**.
> *English: see the short guide at the bottom; the app UI can be switched to English anytime in tab 07.*

---

## 1. Persiapan awal (sekali saja)

**Yang dibutuhkan**
- Windows 10/11 64-bit, kartu grafis yang mendukung OpenGL 2.1 (hampir semua PC/laptop).
- PES 2021 dengan **Sider** dan folder **livecpk** berisi face (mis. patch yang memakai
  `...\SiderAddons\livecpk\faces\Asset\model\character\face\real\<ID>\`).
  Face-face inilah yang dipakai sebagai **base** (dasar bentuk kepala, telinga, leher) dan **donor rambut/jenggot**.
- Ruang disk ±2 GB (aplikasi + library + hasil). Tidak perlu install Python.

**Langkah**
1. Ekstrak ZIP ke folder yang bisa ditulisi, mis. `D:\Tools\OkarinFaceGenerator\` (jangan di `Program Files`).
2. Jalankan **`OkarinFaceGenerator.exe`**. (`OkarinFaceGeneratorWorker.exe` dipakai otomatis di latar belakang,
   tidak perlu dibuka.)
3. Buka tab **07 PENGATURAN**:
   - **Bahasa / Language**: Indonesia atau English.
   - **Sumber base** → **Tambah folder…** → pilih folder cpk face Anda, mis. `...\SiderAddons\livecpk\faces`
     (atau langsung folder `...\face\real`). Boleh beberapa folder; urutan atas = prioritas bila ID sama.
   - Klik **Bangun / perbarui library**. Aplikasi mengindeks semua face di folder itu.
     **Butuh waktu**: ±12.000 face sekitar 20–25 menit di CPU 6 core. Bisa dihentikan (tutup aplikasi) dan
     dilanjutkan nanti — yang sudah selesai tidak diulang.
4. Buka tab **06 PASANG KE GAME** dan isi **Folder cpk Sider** (folder yang berisi `Asset\...`, mis. `livecpk\faces`).

---

## 2. Cara pakai (Studio Editor Tab 01–07)

Menu navigasi kiri bisa disembunyikan/ditampilkan kapan saja (`◧ / ☰` atau pintasan **`Ctrl+\`**) agar kanvas 3D & editor tekstur lebih lega.

| Tab | Yang dilakukan |
|---|---|
| **01 FOTO & PROFIL** | Tarik foto wajah ke kotak (`jpg`/`png`/`webp`). Mendukung **1 foto depan** maupun **multi-sudut 2–4 foto** (depan + samping 90° kanan/kiri + belakang 180°), atau **satu lembar *contact sheet* 2×2** (dipotong otomatis dengan proporsi 4:3 bersih). Foto paling lurus otomatis jadi foto utama ★. Isi **Nama pemain** dan **Face ID / Player ID** secara manual atau lewat tombol **Cari ID dari Player.bin…** (opsional sesuai patch di Tab 07). Mendukung **Simpan / Buka proyek** (`proyek\`) serta **Generate Massal** untuk banyak pemain sekaligus. |
| **02 GENERATE** | Pilih mode rambut: **Donor Library**, **AI Adaptif**, atau **AI Hybrid 3D ★** (default — memilih topologi Konami terbaik lintas 12.186 variasi, menyelaraskan *hairline*, membentuk volume & *barber skin-fade* otomatis). Klik **BUAT FACE OTOMATIS**, atau coba kandidat berikutnya lewat **NEXT** / strip kandidat cepat / **Pilih manual…**. |
| **03 BENTUK & TEKSTUR** | **Live PBR 3D Viewport** (normal map pori 1024px + specular/roughness *real-time*), **3D Sculpt ala Blender** (*Grab / Draw / Smooth / Inflate* dengan kunci **Front Faces Only 180°** + overlay **Wireframe** + tombol kamera cepat & pintasan `[ ]`), 62 slider anatomi dengan pencarian & filter **Esensial / Semua**, kartu **Kumis & Jenggot** (4 sakelar independen 2D/3D + tombol **Cukur Bersih Semua**), kontrol warna/fade rambut (*swatch* cepat + `Fade samping: Otomatis/Mati/Low/Mid/High`), serta mode **Bandingkan foto** (*side by side* & *overlay*). Klik **TERAPKAN** untuk menyimpan perubahan ke file final. |
| **04 EDIT TEKSTUR** | Editor tekstur gaya **Photoshop** untuk wajah, rambut, lengan (`arm_bsm`), dan paha (`thigh_bsm`): 10 alat (*Stamp `S`*, *Haluskan `R`*, *Kuas `B`*, *Pipet `I`*, *Kulit Base `E`*, *Kembalikan `H`*, *Tato `T`*, *Janggut `G`*, *Pan*, *Zoom*), galeri preset janggut, serta **Tato** klik langsung di 2D atau 3D (otomatis hapus latar & membungkus leher/lengan/kaki). `Ctrl+Z` / `Ctrl+Y`, lalu **SIMPAN EDITAN**. |
| **05 PREVIEW 3D** | Turnaround tampak depan / ¾ / samping plus lengan & paha. Pilih **Miniface**: render 3D sistem atau potongan foto asli (latar dihapus otomatis). |
| **06 PASANG KE GAME** | **EXPORT** ke folder `HASIL\` (+ ZIP). Centang *Install langsung ke game* untuk memasang ke Sider; face lama dicadangkan sebagai `<ID>.bak` dan bisa dibatalkan lewat **Kembalikan backup**. Setiap export otomatis tersimpan sebagai proyek (`proyek\<Nama> (<ID>)`). |
| **07 PENGATURAN** | Bahasa (Indonesia / English), tema warna studio (5 tema dengan ikon vector auto-tint), **Database pemain PES (`Player.bin` — opsional sesuai patch)**, folder library, sumber base, dan **Folder Data game** + *Ambil model lengan & paha* (dibaca lokal dari game/patch, tidak ikut distribusi rilis). |

**Kontrol Preview 3D**: klik kiri + seret = putar, klik tengah + seret = putar bebas, klik kanan + seret = geser, roda = zoom, klik ganda = reset kamera.

**Tips foto terbaik**
- **1 Foto Depan**: wajah menghadap lurus, ekspresi netral (mulut tertutup), pencahayaan merata, resolusi wajah ≥ 400 px, tanpa kacamata/topi.
- **Multi-Sudut (2–4 Foto)**: minimal 2 foto (**Depan + 1 Samping 90° kiri/kanan**), maksimal 4 foto (**Depan + R90 + L90 + Belakang 180°**) dari sesi foto & pencahayaan yang sama (lembar 2×2 studio otomatis terbelah rapi). Foto samping mengisi bentuk profil rahang–hidung–dagu sekaligus tekstur pipi & pori samping; foto belakang 180° mengisi tekstur kulit tengkuk bawah polos.

---

## 3. Folder & file

| Lokasi (di samping exe) | Isi |
|---|---|
| `library\` | indeks base, rambut, & jenggot 3D (dibuat oleh "Bangun library"), thumbnail |
| `work\` | face yang sedang dikerjakan per ID (+ `work\photos\` potongan lembar foto) |
| `proyek\` | proyek tersimpan per pemain (dapat dibuka lagi di tab 01) |
| `HASIL\` | hasil export (struktur cpk + ZIP + preview) |
| `gui_settings.json` | pengaturan lokal (berisi path lengkap folder ini) |

**Update dari versi sebelumnya (`v1.0.1` / `v1.0.0` / `0.2.0-beta`)**:
- Ekstrak `v1.0.2` ke folder baru, lalu salin **`library\`, `work\` dan `proyek\` saja** dari versi lama.
- **Jangan salin `gui_settings.json`** — atur ulang tab 06/07 sekali saja agar path mengarah ke folder `v1.0.2`.
- Jika `library\` berasal dari versi `0.2.0-beta`, langsung bisa dipakai; klik **Bangun / perbarui library** sekali jika Anda menambah folder face baru atau upgrade dari `0.1.x-beta`.

---

## 4. Masalah umum & batasan

- **"Library base masih kosong"** → lakukan langkah 3 di Persiapan awal (tab 07).
- **Proses gagal** → buka panel log di pojok kanan bawah (`▲ Tampilkan Log`) atau cek `work\gui_errors.log`. Coba **NEXT** (base lain) atau foto lain.
- **Antivirus memblokir exe** → exe dikemas dengan PyInstaller tanpa sertifikat berbayar; tambahkan folder aplikasi ke pengecualian antivirus.
- **Warna mata / Bola mata sendiri**: tanpa *Bola mata sendiri*, game tetap mewarnai tengah iris sesuai data pemain; dengan *Bola mata sendiri*, iris berwarna penuh sesuai pilihan tetapi arah tatapan lurus seperti face patch custom eye.
- **Face di game ingin dikembalikan** → tab 06 → **Kembalikan backup** pada ID yang sama.

---

## Terima kasih

- **plople_** — riset & ekstensi komunitas (kategori donor rambut/jenggot, transfer tekstur jenggot, backup ZIP saat pasang ke game, isi otomatis nama/ID pemain) yang menginspirasi berbagai peningkatan pada aplikasi ini.

## English (Quick Guide)

1. Unzip to a writable folder and run **OkarinFaceGenerator.exe** (no Python needed; runs 100% offline on CPU).
2. Tab **07 SETTINGS**: switch language to English, **Base sources → Add folder…** (your Sider `livecpk\faces`), then **Build / update library** (~20–25 min for ~12,000 faces on a 6-core CPU; resumable).
3. Tab **06 INSTALL**: set your **Sider cpk folder**.
4. Tab **01 PHOTO**: drop 1 front photo (or 2–4 multi-angle photos: Front + 90° sides + 180° back, or a single 2×2 contact sheet), fill player name + ID → tab **02 GENERATE** (with **AI Hybrid 3D ★** hair) → refine in **03 SHAPE & TEXTURE** (live PBR viewport, Blender-style 3D sculpt with 180° lock, 62 sliders, 4-switch beard card) and **04 EDIT TEXTURE** (Photoshop-style UV & tattoo studio) → **06 EXPORT** (backups kept as `<ID>.bak`, **Restore backup** undoes anytime).
5. Updating from beta: copy only `library\`, `work\`, and `proyek\` — **do not** copy `gui_settings.json`.

Unofficial fan tool, not affiliated with KONAMI. Third-party licenses: `THIRD_PARTY_NOTICES.txt` and `licenses\`.
Full release history: `CHANGELOG.md`.
