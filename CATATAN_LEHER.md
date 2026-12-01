# Catatan leher: bahan untuk bertanya ke Gemini

**Status (2026-12-01): DIHENTIKAN atas keputusan pengguna ("jangan dipaksa").** Leher memakai base. Tidak ada kode leher baru di aplikasi. Gemini belum melihat catatan ini.

Catatan ini bisa dibaca tanpa riwayat chat. Riwayat lengkap ada di `catatan.md`, di bagian "Lebar leher dari foto depan (2026-12-01)".

## Prompt siap tempel untuk Gemini

Pakai mode yang tidak mengedit file. Kalau bisa, lampirkan juga gambar di bagian terakhir.

```text
Baca CATATAN_LEHER.md sampai selesai, lalu bagian "Lebar leher dari foto depan (2026-12-01)" di catatan.md. Jawab dalam bahasa Indonesia yang mudah dipahami.

PENTING: jangan membuat, mengubah, atau menghapus file. Jangan menjalankan build, tes, atau git. Jangan mengirim foto atau data ke layanan lain. Cukup baca dan jelaskan.

Tugasmu:
1. Kritik kesimpulan di catatan itu. Apakah berhenti memang masuk akal? Sebutkan maksimal 5 kesalahan atau asumsi penting yang terlewat, dengan alasan dan buktinya (angka, atau file dan baris).
2. Kalau ada pendekatan yang benar-benar berbeda, usulkan maksimal 3. Untuk masing-masing, jelaskan:
   - kenapa bisa melewati batas 18,4-19,1% dari cara menggeser ke samping;
   - cara menjaga garis leher tetap lurus dan peralihan rahang ke leher tetap halus, tanpa menggerakkan sambungan badan, rambut di atas cuping, telinga, atau sisi kepala;
   - uji pertama yang paling murah dan bisa membuktikan ide itu salah SEBELUM coding;
   - data baru yang dibutuhkan dan risikonya.
3. Jawab pertanyaan di bagian "Pertanyaan untuk Gemini".
4. Pisahkan yang kamu baca di kode atau catatan dari dugaanmu. Kalau file atau folder tidak bisa dibuka, katakan. Jangan menebak isinya.

Jangan menurunkan syarat lama supaya lolos, dan jangan memakai data lama sebagai bukti akhir. Kalau tidak ada ide yang layak, katakan saja "lebih baik berhenti".
```

Kalau ada ide yang menarik, kirim jawaban Gemini ke Claude. Claude akan mengeceknya dulu, lalu membuat rencana dan menunggu persetujuan pengguna sebelum coding.

## Masalahnya
- Aplikasi membuat wajah PES 2021 dari foto depan. Bentuk **leher selalu ikut base**, padahal leher base di library hampir seragam (simpangan lebar 3,2 mm).
- Di 22 foto desain yang terbaca, selisih lebar foto − base rata-rata −0,13 mm, dengan simpangan 5,68 mm. Pada 12 wajah selisihnya > 3 mm: 5 foto lebih lebar dan 7 lebih ramping. Jadi **satu koreksi untuk semua wajah tidak akan cocok**.
- **Yang diinginkan:** leher mirip foto, garisnya tetap lurus kalau di foto lurus, dan peralihan dari rahang halus.
- **Yang harus diam:** sambungan ke badan. Sisi kepala, rambut, dan telinga tidak boleh berubah bentuk sebagai efek samping.

## Kondisi mesh dan kode
- Wajah (`face_high.fmdl`) sebagian besar memakai template Konami, dengan titik dan UV yang sama: 10.040 dari 13.045 base. Kulit belakang kepala ada di `hair_high.fmdl`, yang bisa berasal dari donor rambut.
- `shape.build_field` menghitung geseran titik 3D berdasarkan posisinya. Geseran yang sama dipakai untuk wajah, belakang kepala, dan rambut, sedangkan `LiveShaper` menampilkan preview-nya. Kamera foto di aplikasi **tanpa perspektif**.
- `fit.solve` menyesuaikan bentuk wajah, `fit.finish_hair` memasang rambut, dan `fit.conform_nape_to_base` menyesuaikan kulit tengkuk. Slider leher yang ada memakai `shape.neck_params` (untuk daftar kerah) dan `shape.head_field`.
- **Sambungan badan:** di 20 base library dan 30 wajah ekspor yang dicek, sambungannya selalu 25 titik di mesh wajah. Di 20 base, titik tertingginya 86–110 mm di bawah cuping. Mesh badan di game belum dicek.
- **Bug kecil yang belum diperbaiki:** daftar kerah `neck_params` bisa berisi titik jahitan yang bukan sambungan badan: 2 dari 20 base (7 dan 9 titik), dan 9 dari 33 titik di Rumakiek. Pengaruhnya ke bengkoknya leher Rumakiek kecil. Memperbaikinya bisa mengubah proyek lama, karena slider leher juga memakainya.
- **Jangan ubah:** tekstur jenggot yang sudah dibekukan, dan rambut Mode 2 (`hairsculpt.py`, `hairmatch.py`, `peshair*.py`).

## Metode yang sudah dicoba
1. Di foto depan, cari tepi kulit kiri dan kanan dengan GrabCut (`ears.skin_mask`), **30, 35, dan 40 mm** di bawah cuping. Tepi hanya dihitung kalau di luarnya latar. Lewati wajah yang menoleh > 5°.
2. Bandingkan lebarnya dengan model melalui kamera foto yang dicocokkan ke mata, hidung, dan mulut. Ubah hanya kalau rata-rata selisihnya > 3 mm, paling banyak 16 mm.
3. Kulit digeser **ke samping saja**, dengan skala yang sama di kedua sisi. Bobotnya:
   - penuh mulai 35 mm dari kerah (nol dalam 10 mm dari kerah);
   - penuh mulai 14 mm di bawah titik terendah telinga dan akarnya;
   - penuh mulai 35 mm di belakang garis rahang (nol sampai 20 mm);
   - memudar di 50–70 mm di bawah titik terendah itu.
4. Kurangi per 10% sampai cekungan baru di garis luar paling banyak 0,5 mm. Aturan terakhir memeriksanya dari 0 mm di bawah titik terendah itu, sedangkan aturan lama dari 10 mm.

**Alat baca foto:** di 40 kepala baru (seed 8), alat ini membaca 38–39 kepala pada 30–40 mm. Kesalahan rata-ratanya paling banyak 0,32 mm, dan 90% kesalahannya dalam 1,72 mm. Kepala uji dirender tanpa perspektif, jadi **ini belum membuktikan ketelitian di foto asli**.

## Kenapa tidak dipasang
**Uji akhir aturan terakhir gagal.** Di data yang belum pernah dipakai (seed 23, 64 pasangan terbaca, 42 diubah):

| Cek | Hasil | Syarat |
|---|---|---|
| **K1:** sisi leher 15–50 mm di bawah cuping lebih dekat ke bentuk 3D asli | **Gagal: 14,8%** (4,12 → 3,51 mm), membaik di 79% wajah. Seluruh leher di area itu 4,07 → 3,53 mm | Minimal 15%, membaik di dua pertiga wajah, dan seluruh leher di area itu tidak memburuk |
| **K2:** kesalahan lebar (25–40 mm) | Lolos: 6,16 → 2,12 mm, membaik di semua wajah | Maksimal setengahnya, membaik di 80% wajah |
| **K3:** titik yang harus diam | Lolos: 0,000000 mm | 0 |
| **K4:** segitiga terbalik baru | Lolos: 0 | 0 |
| **K5:** cekungan baru dari 0 mm | Lolos: terbesar +0,78 mm | Maksimal +1 mm |

Di seed 23, yang dilebarkan membaik 20,4% dan yang dirampingkan 9,1%. Di seed 22 sebaliknya: 14,7% dan 21,8%. Aturan terakhir lolos di seed 21 (16,9%) dan 22 (18,4%), tetapi keduanya **sudah pernah dipakai**, jadi hasil seed 23 tetap yang menentukan. K1 pernah diubah sebelum uji akhir pertama, supaya hanya menilai area yang memang diubah (sebelumnya sampai kerah). Syarat persentasenya tidak diubah.

**Masalah lain:**
- **Benjolan di bawah cuping:** aturan lama memeriksa cekungan dari 10 mm, sehingga tonjolan di atasnya terlewat. Tonjolan ini terlihat di build penuh Walisson dan di Matheus Blade. Dengan aturan terakhir, cekungan baru terbesar di pasangan desain turun dari 2,58 ke 0,50 mm.
- **Salah baca:** di 2 dari 25 wajah foto yang diubah aturan lama, rahang terbaca sebagai leher karena kepala menunduk atau kerah menutupi leher. Saringan yang dicoba hanya menangkap satu, jadi tidak dipakai.
- **Efek samping di 4 build aturan lama:** per wajah, 6–96 titik rambut bergeser > 1 mm (sampai 4,4 mm, umumnya tidak ke samping). Langkah penyebabnya belum terbukti. Kulit belakang kepala bergeser sampai 6,9 mm, umumnya meluncur sepanjang permukaan, tetapi 4–6 titik per wajah meleset 1–2,2 mm. Bentuk telinga ikut berubah 0,13–0,44 mm. Satu celah `fox_head_shell` melebar dari 0,100 ke 0,286 mm.

### Leher Rumakiek jadi bengkok di game
Pengguna melihat leher di foto dan leher base **lurus**, tetapi lehernya **membengkok** di hasil percobaan. Pengukuran membenarkannya. Jarak tepi leher kiri gambar dari garis tengah ukur (mm):

| Di bawah cuping | 30 mm | 45 mm | 60 mm |
|---|---|---|---|
| Foto | 67,7 | 66,6 | 66,2 |
| Base | 65,3 | 65,8 | 65,9 |
| Percobaan | 68,4 | **69,0** | 67,3 |

- **Foto tidak terpotong.** Tepi leher terbaca sampai 65 mm, dan foto menampilkan sampai 102 mm di bawah cuping.
- **Penyebab utama:** metode hanya membaca 30–40 mm, memakai perubahan yang hampir sama sampai sekitar 50 mm, lalu memudarkannya. Padahal selisih lebar total foto − base mengecil dari **7,0 mm** (30 mm) ke **3,6 mm** (60 mm).
- **Penyebab yang belum pasti:** dibanding base, sisi kiri butuh 2,4 → 0,3 mm dan kanan 4,6 → 3,3 mm (30 → 60 mm), tetapi perubahannya dibagi rata. Beda kiri-kanan ini bisa asli, atau karena sudut kepala salah terbaca sekitar 1°.
- **Witan:** pengguna belum memberi penilaian soal leher percobaannya.

## Batas hasil terbaik yang diukur
Di 117 wajah lama (seed 21–23), kulit digeser ke samping memakai **tepi asli yang sudah diketahui**. Metode sungguhan masih bisa salah membaca foto. Angka ini hanya untuk cara menggeser dan bobot yang diuji, jadi **bukan bukti untuk semua metode**:

| Cara | Sisi leher lebih dekat | Kurva makin salah > 0,5 mm* | Segitiga terbalik baru | Geseran terbesar |
|---|---|---|---|---|
| Metode terakhir | 16,7% | 38% | 0 | 7 mm |
| Lebar total tepat di tiap tinggi, pudar 50–70 mm | 18,4% | 53% | 0 | 8 mm |
| Lebar total tepat di tiap tinggi, sampai kerah | 18,4% | 42% | 0 | 27 mm |
| Tepi kiri dan kanan tepat, pudar 50–70 mm | 19,1% | 55% | 6 | 14 mm |
| Tepi kiri dan kanan tepat, sampai kerah | 19,1% | 26% | **238** | 37 mm |
| Garis lurus per sisi, pudar 50–70 mm | 18,7% | 51% | 6 | 13 mm |
| Garis lurus per sisi, sampai kerah | 18,7% | 25% | **191** | 19 mm |

*Cek kurva utuh per sisi (25–60 mm) terhadap kepala asli. Yang dihitung hanya sisi terburuk tiap wajah.

**Fakta lain:**
- 44 dari 50 foto yang menghadap depan terbaca di 30–40 mm. Dari 44 foto itu, yang terbaca tanpa putus sampai 50 / 55 / 60 / 65 / 70 mm ada 40 / 33 / 26 / 21 / 15. Terbaca **belum tentu benar**: di bawah itu, beberapa bacaan menyimpang jauh, kemungkinan karena bahu atau pakaian.
- Antara 30 dan 60 mm, selisih foto − base berubah > 2 mm di 15 dari 26 foto. Di simulasi, ini terjadi di 60% wajah. Kebutuhan sisi kiri dan kanan berbeda dengan median 4,3 mm (di 45 mm), sebagian karena penyejajaran kedua kepala.
- Kesalahan sisi leher di simulasi lebih terkait dengan **maju-mundurnya leher** (r = 0,78) daripada lebarnya (r = 0,25), dan foto depan tidak memperlihatkan maju-mundur itu. Lebar dan kedalaman leher antarkepala tidak berhubungan (r = +0,04).
- **Perspektif belum diuji.** Perkiraan kasar: leher 125 mm yang berada 100 mm di belakang tengah wajah tampak ±4 mm lebih sempit kalau difoto dari 3 m.

**Draf saran terakhir:** berhenti membuat metode otomatis. Alternatifnya slider manual ±4 mm total, tetapi **pengguna memilih berhenti**.

## Cek yang benar dan yang salah
- **Pakai cek kurva utuh, per sisi:** kurangi setiap tepi dengan garis lurus antara kedua ujungnya, bandingkan dengan kurva acuan yang diperlakukan sama, lalu ambil selisih terbesar. Dibanding base, kesalahannya boleh bertambah paling banyak 0,5 mm. Di foto, kesalahan Rumakiek bertambah 1,31 mm di kiri dan 0,52 mm di kanan (**gagal**, kanan tipis). Di Witan malah berkurang, yaitu 0,17 dan 0,12 mm (lolos). Cek ini dibuat **setelah** kasus Rumakiek terlihat, dan ketelitiannya di foto belum diuji.
- **Jangan pakai K6 lama** (satu simpangan terbesar beserta tandanya). K6 menilai dua tonjolan 1,5 mm di tinggi berbeda sebagai 0,00 mm, tetapi melonjak 2,01 mm saat garis S hanya berubah 0,02 mm.
- Periksa garis luar mulai dari **0 mm** di bawah cuping. Lihat dari dekat sampai kerah, dari depan, samping, dan belakang. Buat build penuh untuk perubahan terbesar ke dua arah **sebelum** uji akhir.
- Jangan mengambil skala dari titik template yang bernomor sama. Skalanya bisa salah sampai 13%. Pakai titik wajah yang ditemukan di mesh masing-masing.
- Bandingkan dengan hasil sederhana tanpa foto. Uji juga alat penilai: kepala dengan dirinya sendiri, dan kepala yang diperbesar 5%, harus bernilai 0.

## Ide yang belum diuji (bukan saran yang sudah terbukti)
1. **Model bentuk leher dari library**, mirip cara `ears.py` mencari telinga alami. Cari bentuk leher yang paling mungkin dari tepi foto, dengan sambungan badan dan rahang dikunci. Risikonya, foto depan tetap tidak menunjukkan maju-mundur leher, dan leher library hampir seragam.
2. **Pilih base atau pinjam leher** yang bentuknya sudah cocok. Risikonya, perubahan base juga mengubah wajah atau telinga, sedangkan leher pinjaman harus menyatu dengan rahang, belakang kepala, dan badan.
3. **Foto samping untuk maju-mundur leher.** Risikonya, postur kepala bisa terbaca sebagai bentuk leher, dan tidak semua pengguna punya foto samping yang layak.
4. **Hitung perspektif kamera** sebelum mengukur lebar leher. Jarak kamera jarang diketahui dari satu foto.
5. **Pakai leher base kalau cek kurva memburuk.** Ini bisa mencegah leher jadi bengkok kalau ceknya akurat, tetapi tidak menambah kemiripan dan bisa membuat K1 makin sulit lolos.

## Pertanyaan untuk Gemini
1. Apakah batas 18,4–19,1% berlaku untuk cara menggeser ini saja, atau juga untuk model bentuk yang mengubah maju-mundur leher? Bagaimana membuktikannya dengan murah?
2. Bisakah model leher dari library menebak maju-mundur lebih baik daripada leher rata-rata, hanya dari foto depan? Bagaimana mengujinya tanpa kebocoran data?
3. Bagaimana membedakan leher yang memang tidak simetris, kepala yang sedikit menoleh, dan efek perspektif dari satu foto?
4. Bagaimana menghaluskan peralihan dari rahang ke leher, lalu ke sambungan badan yang diam, tanpa benjolan atau segitiga terbalik?
5. Bagaimana mengenali rahang, bahu, atau kerah yang terbaca sebagai leher? Saringan sebelumnya hanya menangkap satu dari dua kasus.
6. Adakah cara menjaga rambut dan belakang kepala tetap sama, sambil membuat leher di sekitarnya pas?

## Aturan kalau dilanjutkan
- **Data terpakai:** seed 1–8 (telinga, rahang, dan alat leher), 11–12 (bentuk telinga), dan 21–23, serta semua 51 foto. Uji akhir baru perlu seed 24 atau lebih, dan klaim tentang foto perlu foto baru. Lewati semua kepala yang pernah dipakai, dan 400 kepala yang diambil untuk tiap seed 21–23.
- Tulis kriteria **sebelum** membuat atau membuka data akhir. Jangan melonggarkannya, dan buka data akhir hanya sekali. Jangan mengulang uji sampai kebetulan lolos. Satu syarat gagal berarti tidak dipasang.
- Metode otomatis baru harus memakai **K1–K5 tanpa perubahan**, ditambah cek kurva utuh per sisi (kesalahan bertambah ≤ 0,5 mm).
- Opsi harus mati sejak awal. Saat mati, hasil file game harus sama persis dengan sebelumnya. Tes di game menentukan apakah hasilnya layak dipakai, tetapi **tidak menghapus kriteria yang gagal**.
- Claude tetap satu-satunya yang mengedit file. Gemini hanya memberi kritik dan ide.

## File dan gambar
- **Diabaikan git, jadi mungkin tidak bisa dibuka Gemini:** `work/leher_tidak_dipasang/`
  - `leher.patch` dan `file/`: kode percobaan. **Jangan dipasang.**
  - `uji/`: skrip dan data uji. `neck_fresh.py` memuat kriteria terakhir, `neck_facts3.py` dan log-nya memuat batas terbaik, `neck_curve.py` memuat cek kurva, dan `neck_join.py` memeriksa sambungan badan.
  - `rencana_leher_draf.md`: draf slider manual yang dihentikan, untuk referensi saja.
  - Beberapa skrip masih memakai folder sementara milik Claude, jadi belum tentu bisa langsung dijalankan.
- **Gambar untuk dilampirkan ke Gemini:** `HASIL/_uji_rambut/Leher (percobaan, tidak dipasang)/`
  - `rumakiek_tepi_leher.jpg` dan `witan_tepi_leher.jpg`: hijau = foto, kuning = base, merah = percobaan.
  - `rumakiek_foto_sebelum_sesudah.jpg` dan `witan_foto_sebelum_sesudah.jpg`
  - `benjolan_aturan_lama_baru.jpg`
- Gambar itu memuat foto pemain. **Kalau dilampirkan, gambarnya dikirim ke Google.**
- **Versi dengan leher base:** `HASIL/_uji_rambut/Telinga 4 (bentuk dari foto)/`
