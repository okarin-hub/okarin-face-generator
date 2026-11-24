# Okarin Face Generator 0.2.0-beta — foto → face PES 2021

Membuat face pemain PES 2021 dari foto: memilih base yang paling mirip, membentuk wajah mengikuti foto
(depan, ¾ dan samping), menempelkan tekstur foto, memindah rambut, lalu memasangnya ke game lewat Sider.

> **Public beta**: masih bisa ada bug. Face lama selalu dicadangkan (`<ID>.bak`) dan bisa dikembalikan dengan
> tombol **Kembalikan backup**.
> Aplikasi berjalan **offline** di komputer Anda; foto tidak dikirim ke mana pun.
> *English: see the short section at the bottom; the app itself can be switched to English in tab 07.*

---

## 1. Persiapan awal (sekali saja)

**Yang dibutuhkan**
- Windows 10/11 64-bit, kartu grafis yang mendukung OpenGL 2.1 (hampir semua).
- PES 2021 dengan **Sider** dan folder **livecpk** berisi face (mis. patch yang memakai
  `...\SiderAddons\livecpk\faces\Asset\model\character\face\real\<ID>\`).
  Face-face inilah yang dipakai sebagai **base** (dasar bentuk kepala, telinga, leher) dan **donor rambut**.
- Ruang disk ±2 GB (aplikasi ±1 GB + library + hasil). Tidak perlu install Python.

**Langkah**
1. Ekstrak ZIP ke folder yang bisa ditulisi, mis. `D:\Tools\OkarinFaceGenerator\` (jangan di `Program Files`).
2. Jalankan **`OkarinFaceGenerator.exe`**. (`OkarinFaceGeneratorWorker.exe` dipakai otomatis oleh aplikasi,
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

## 2. Cara pakai

| Tab | Yang dilakukan |
|---|---|
| **01 FOTO** | Tarik foto wajah ke kotak (jpg/png/webp). Boleh beberapa foto sekaligus, atau **satu gambar lembar** berisi beberapa sudut (dipotong otomatis per kepala). Tiap foto diberi label: depan / ¾ kiri / ¾ kanan / samping / belakang. Foto yang paling lurus otomatis jadi foto utama ★. Isi **Nama pemain** dan **Face ID / Player ID** (pemain di PES yang wajahnya diganti). **Buka proyek…** membuka face yang pernah disimpan untuk diedit lagi; **Simpan proyek** menyimpannya (folder `proyek\`). |
| **02 GENERATE** | **⚡ BUAT FACE OTOMATIS**: memilih base & rambut termirip lalu membuat face. **NEXT** = coba base berikutnya. **Pilih manual…** = cari base / rambut sendiri (mode List / Grid). Pratinjau base & rambut terpilih tampil berdampingan. Face berformat BC7 (sering face patch terbaik) bisa jadi base dan donor rambut. Base bermesh kepala khusus tidak bisa diberi rambut donor (ditandai). |
| **03 BENTUK & TEKSTUR** | 62 slider bentuk wajah, kepala & leher (mis. bibir atas/bawah, kelopak, alis, cekungan pipi, rahang, seluruh dagu, besar/kecil leher), opsi tekstur & warna kulit (termasuk hapus kumis & jenggot foto, tutup mulut & netralkan senyum, warna mata / iris dengan pratinjau, opsi **Bola mata sendiri** untuk iris berwarna penuh di game), 17 slider bentuk rambut (termasuk geser rambut kiri-kanan / naik-turun / maju-mundur agar pas dengan garis rambut), kumis & jenggot 3D (pakai/buang + 5 slider bentuk) dan warna terpisah untuk rambut 3D, rambut cat di kulit kepala, alis, kumis & jenggot — langsung terlihat di 3D. **TERAPKAN** untuk membuat file final. Mode *Bandingkan* menumpuk foto di atas model. |
| **04 EDIT TEKSTUR** | **Tato**: alat *Tempel gambar* — klik di tekstur atau langsung di model 3D (bayangan tato tampil sebelum klik); membungkus leher / lengan / kaki, bisa melingkar penuh; lebar/tinggi + kunci proporsi; latar gambar dibuang otomatis. Tekstur: wajah, rambut, **lengan** (`arm_bsm`) dan **kaki** (`thigh_bsm`, perlu dukungan patch: tampil di Football Life 2027, belum di Garuda PES 2026). Rapikan tekstur wajah **atau tekstur rambut**: stamp/clone (Alt+klik sumber), haluskan, kuas warna, kulit base, kembalikan. Ctrl+Z / Ctrl+Y. **SIMPAN EDITAN**. Satu titik tekstur rambut dipakai banyak helai sekaligus, jadi cat berlaku untuk semua helai dengan pola itu; bila kumis/jenggot 3D dipakai, separuh kanan atlas adalah salinan khususnya. Warna yang dicat tetap, tidak ikut slider warna rambut. |
| **05 PREVIEW** | Tampak depan / ¾ / samping, plus tangan & kaki. Pilih **miniface**: render sistem atau potongan foto asli (latar dihapus). |
| **06 PASANG KE GAME** | **EXPORT** ke folder hasil (+ ZIP). Centang *Install langsung ke game* untuk memasang ke Sider; face lama disimpan sebagai `<ID>.bak`. **Kembalikan backup** untuk membatalkan. Tiap export otomatis disimpan sebagai proyek (`proyek\<Nama> (<ID>)`), jadi face yang ternyata masih salah di game bisa dibuka lagi lewat tab 01 → **Buka proyek…**. |
| **07 PENGATURAN** | Bahasa, folder library, sumber base, **Folder Data game** + *Ambil model lengan & paha* (dari game atau folder livecpk patch berisi `common_package.fpk`; model hanya dibaca, tidak ikut rilis). |

Setelah install, jalankan game lewat Sider seperti biasa dan buka pemain dengan ID tersebut.

**Preview 3D**: klik kiri + seret = putar, klik tengah (scroll) + seret = putar bebas, klik kanan + seret = geser,
roda = zoom, klik ganda = reset. Dengan alat *Tempel gambar*, klik kiri tanpa seret = tempel tato.

**Tips foto**
- Foto depan: wajah lurus ke kamera, netral (mulut tertutup), cahaya rata, wajah minimal ±400 px, tanpa
  kacamata/topi.
- Tambahan dari **sesi foto yang sama** (zoom & cahaya mirip), latar polos paling bagus:
  ¾ kiri/kanan (±30–60°) dan samping 90° kiri/kanan. Garis luar wajahnya dipakai untuk pipi, rahang dan
  profil jidat–dagu; foto ¾ dan samping juga mengisi tekstur sisi wajah. Foto belakang kepala diabaikan.
- Rambut menentukan kemiripan: bila rambut otomatis kurang pas, pilih donor sendiri lewat **Pilih manual…**.

---

## 3. Folder & file

| Lokasi (di samping exe) | Isi |
|---|---|
| `library\` | indeks base & rambut (dibuat oleh "Bangun library"), thumbnail |
| `work\` | face yang sedang dikerjakan per ID (+ `work\photos\` potongan lembar foto) |
| `HASIL\` | hasil export (struktur cpk + ZIP + preview) |
| `gui_settings.json` | pengaturan (berisi path lengkap ke folder ini) |

**Update dari versi lama**: ekstrak versi baru ke folder baru, lalu salin **`library\`, `work\` dan `proyek\` saja**
dari versi lama. **Jangan salin `gui_settings.json`** — isinya menunjuk ke folder versi lama, sehingga versi
baru diam-diam tetap memakai library dan folder hasil milik versi lama. Atur ulang tab 06/07 (sekali saja).
- Library dari **0.1.7-beta**: bisa dipakai; klik **Bangun / perbarui library** sekali untuk indeks baru 0.2.0-beta
  (warna rambut donor, rambut donor seperti foto ±1 jam, jenggot 3D ±10 menit). Bisa dihentikan dan dilanjutkan.
- Library dari **0.0.5-beta** – **0.1.6-beta**: bisa dipakai; klik **Bangun / perbarui library** sekali (siluet rambut
  tanpa janggut 3D, kategori panjang & keriting donor yang baru, preset jenggot). Bisa dihentikan dan dilanjutkan. Dari 0.1.0-beta: bila kaki di tab 04
  berlabel *Both legs (mirrored)*, klik sekali **Ambil model lengan & paha** di tab 07.
- Library dari **0.0.4-beta**: klik **Bangun / perbarui library** sekali; indeks rambut dibangun ulang (bisa
  dihentikan dan dilanjutkan).
- Library dari **0.0.3-beta** atau **0.0.1-beta**: klik **Bangun / perbarui library** sekali. Face BC7 diperiksa
  ulang sebagai base dan indeks rambut dibangun ulang (bisa dihentikan dan dilanjutkan).
- Library dari **0.0.2-beta**: sebaiknya **dibuat ulang** (pilihan base bisa berbeda dari seharusnya).
- Face yang sudah ada di `work\` perlu di-**Generate** ulang agar perbaikan tekstur versi ini terpakai.

---

## 4. Masalah umum & batasan

- **"Library base masih kosong"** → lakukan langkah 3 di Persiapan awal.
- **Proses gagal** → detail ada di log bagian bawah jendela. Coba **NEXT** (base lain) atau foto lain.
- **Wajah tidak terdeteksi** → foto kurang jelas / terlalu miring / terlalu kecil.
- **Face di game rusak / ingin kembali** → tab 06 → **Kembalikan backup** (ID yang sama).
- **Antivirus memblokir exe** → exe dibuat dengan PyInstaller dan belum ditandatangani; izinkan foldernya.
- Bentuk dibangun dengan menekuk base: bagian tanpa "pegangan" dari foto (tengkorak, telinga, rongga mata)
  tetap milik base. Gunakan slider di tab 03 untuk penyesuaian akhir.
- Foto samping diasumsikan dari sesi yang sama dengan foto depan (skala mirip).
- Foto tersenyum dinetralkan di mulut; pipi yang terangkat dan kerut mata saat tersenyum tetap terbawa. Foto netral
  tetap paling bagus.
- Warna mata ditulis ke tekstur bola mata di folder face; tanpa **Bola mata sendiri** game tetap mewarnai tengah iris
  dari data pemain. Dengan **Bola mata sendiri** iris berwarna penuh, tetapi mata menatap lurus (tidak ikut melirik),
  sama seperti face patch yang punya mata sendiri.
- Satu foto berisi dua orang berdampingan ikut dipotong jadi dua; periksa daftar foto setelah menambah foto.
- Rambut terang (pirang platina / abu-abu) di tekstur wajah hanya dikenali bila base menyimpan mask rambut di
  alpha teksturnya (hampir semua base); di ±2% base tanpa mask itu, hanya rambut yang lebih gelap dari kulit.
- Kumis dan jenggot dagu dari foto ikut secara bawaan (wajah orangnya sendiri); hilangkan dengan slider
  **Hapus kumis & jenggot foto (%)** di tab 03, atau **Kulit base** di tab 04.

---

## Terima kasih

- **plople_** — riset & ekstensi komunitas (kategori donor rambut/jenggot, transfer tekstur jenggot dari base
  jenggot, backup ZIP saat pasang ke game, isi otomatis nama/ID pemain) yang menjadi bahan perbaikan aplikasi ini.

## English (short)

1. Unzip to a writable folder and run **OkarinFaceGenerator.exe** (no Python needed; works offline).
2. Tab **07 SETTINGS**: choose English, **Base sources → Add folder…** (your Sider `livecpk\faces`), then
   **Build / update library** (about 20–25 minutes for ~12,000 faces on a 6-core CPU; resumable).
3. Tab **06**: set the **Sider cpk folder**.
4. Tab **01**: drop a front photo (plus ¾ / 90° side photos, or one contact sheet), set name + player ID →
   tab **02**: **CREATE FACE AUTOMATICALLY** → tweak in **03/04** → **06 EXPORT** (optionally install; the old
   face is kept as `<ID>.bak`, **Restore backup** undoes it).
5. Updating: copy only `library\` and `work\` from the old version, **not** `gui_settings.json` (it points to
   the old folder), then click **Build / update library** once (the hair index is rebuilt).
   Rebuild a library made by 0.0.2-beta.

Thanks to **plople_** for the community research and extension that informed several improvements.

Unofficial fan tool, not affiliated with KONAMI. Third-party licenses: `THIRD_PARTY_NOTICES.txt` and `licenses\`.
Changes per version: `CHANGELOG.md`.
