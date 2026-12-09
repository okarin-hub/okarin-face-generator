# Catatan perkembangan — Okarin Face Generator (foto → face PES 2021)

Semua pekerjaan dicatat di sini, terbaru di atas. Setiap rilis punya folder sendiri di
`released\OkarinFaceGenerator-v<versi>\`; folder pengembangan (kode, `.venv`, `work\`, `library\`) tidak ikut berubah.
Pekerjaan yang belum dirilis dicatat di bagian **Belum dirilis**, lalu dipindah ke nomor versi saat rilis.

## Belum dirilis

- **Pekerjaan ini diparkir (2026-12-09):** pengguna ingin kembali ke kode rilis v1.1.0 untuk menyusun ulang tahap. Semua pekerjaan sesudah v1.1.0 (tahap A–D, Poin 2, Tahap 1, rencana port v3o) disimpan di cabang `poin2-kulit-kepala`, dan kerja baru dimulai di cabang dari tag `v1.1.0`. Bahan uji tekstur tetap di `G:/Penyimpanan/Okarin_Tahap1/tekstur/`.
- **Tahap 1, rencana port v3o (2026-12-09, kode tidak berubah):** pengguna menerima v3o setelah cek game Bonomi. Draf rencana memasukkannya ke GUI ditulis di `RENCANA_PORT_v3o.md` (G:). Model versi GPU terbukti juga jalan di CPU (1,84 detik per ubin, selisih paling besar 0,0017), jadi cukup satu file. Di ZIP model itu sekitar 182 MB, tidak muat batas 438,5 MB. Pengguna memilih model ikut paket rilis (ZIP boleh naik) dan rilis memakai GPU. Uji percepatan: FP16 3,4x lebih cepat tapi hasilnya rusak; lebih sedikit potongan LaMa (hingga 2,6x) mengubah tampilan di atas batas yang terukur. Jadi v3o tidak diubah.
- **Tahap 1, uji opsi putaran 11 (2026-12-09, 13 wajah, kode tidak berubah):** v3o dibangun untuk 13 wajah uji dengan GPU (sekitar 17 menit). Tidak ada cacat baru, dan dahi wajah 09 yang bercak ikut rata. Gerbang terkunci G1/G2/G3 tidak lulus karena ukurannya ikut menghitung cat rambut, peralihan lembut, dan beda CPU/GPU; pita juga kena potongan kecil di bawah mata dan tepi janggut dagu. Cek game Bonomi v3o: bercak dan helai dahi hilang di 3 sudut. Sisanya, area pita lebih halus (pori lebih sedikit) daripada pipi. Pengguna menerima v3o sebagai perbaikan dahi.
- **Tahap 1, uji opsi putaran 10 (2026-12-09, dahi Bonomi, kode tidak berubah):** v3o mengisi ulang tepi foto di dahi (bekas poni foto) dengan LaMa, dan terang-gelapnya dijembatani dari kulit di kedua sisi. Tepi tempelan dan helai rambut di dahi Bonomi hilang di 0/35 derajat. Gerbang: G1 lulus, G2 dan G3 gagal tipis; 13 wajah belum dicek. v3n ditolak karena juga mengenai mata, bibir, dan janggut dagu. LaMa kini jalan di GPU (DirectML) lewat model yang diubah bentuknya (`buat_lama_dml.py`): 0,25 detik per ubin dibanding 2,2 detik, build Bonomi 434 -> 89 detik, hasil sama.
- **Tahap 1, uji opsi putaran 9 (2026-12-09, foto Bonomi, kode tidak berubah):** v3m dibangun dari foto Bonomi dengan ID FL aslinya (170827) untuk cek di game, beserta pembanding v0. Area foto tidak berubah; kulit di luar foto mengikuti tampilan LaMa. Di game, sisi wajah dan leher menyatu; bercak terang di tengah dahi (dari foto, juga ada di v0) masih terlihat karena rambutnya pendek.
- **Tahap 1, uji opsi putaran 8 (2026-12-09, 9 wajah lain, kode tidak berubah):** v3m dibangun untuk 13 wajah uji (set seragam untuk cek di game), sekitar 5 menit per wajah di CPU.
- **Tahap 1, uji opsi putaran 7 (2026-12-08, wajah 02/03/13/07, kode tidak berubah):** garis dan noda LaMa di depan telinga wajah 02, 03, 13 dihapus di v3m (pemeriksa bercak juga di tahap wajah); 02 bersih, 03 dan 13 tinggal bekas samar, tampilan 07 tetap.
- **Tahap 1, uji opsi putaran 6 (2026-12-08, 12 wajah lain, kode tidak berubah):** v3g dibuat untuk 12 wajah uji. 9 wajah bersih. Wajah 02, 03 dan 13 masih punya cacat ubin LaMa di depan telinga dari tahap wajah. Waktunya sekitar 8,5 menit per wajah di CPU.
- **Tahap 1, uji opsi putaran 5 (2026-12-08, wajah 07, kode tidak berubah):** bercak hitam di depan telinga pada tampilan LaMa pilihan pengguna dihapus di v3g, tanpa mengubah bagian lain (v3d ditolak karena terlalu mulus). Penyebab aslinya satu ubin LaMa sesudah langkah rambut, bukan sudut ubin tahap wajah.
- **Tahap 1, uji opsi putaran 4 (2026-12-08, wajah 07, kode tidak berubah):** pengguna memilih tampilan LaMa yang halus-natural; bercak persegi di depan telinga (sudut ubin LaMa) dihilangkan di v3d. Masih eksperimen: sekitar 7,5 menit per wajah di CPU.
- **Tahap 1, uji opsi putaran 3 (2026-12-08, wajah 07, kode tidak berubah):** v2c menutup area pelipis–jambang yang dicat ulang langkah rambut, dengan tekstur samping sedikit lebih halus. LaMa yang diperluas bertahap tetap menghasilkan kulit mulus, jadi tidak dipakai. Menunggu cek pengguna.
- **Tahap 1, uji opsi putaran 2 (2026-12-08, wajah 07, kode tidak berubah):** celah samping mata/pelipis di v2 ditemukan penyebabnya dan ditutup di v2b; LaMa (diunduh atas izin pengguna) dibandingkan dan kalah karena mengisi kulit mulus. Lembar di G:, menunggu pilihan pengguna.
- **Tahap 1, uji opsi kulit base ikut detail foto (2026-12-08, wajah 07, kode tidak berubah):** sesudah penilaian buta `detail_match` gagal (5 dari 13), dua cara meratakan detail kulit foto ke kulit base di luar foto dicoba di satu wajah: pita base disamakan ke foto (v1) dan tempel pola kulit foto (v2). Hasil dan lembar banding di G:, menunggu pilihan pengguna.
- **Tahap 1, uji penghalus detail kulit foto (2026-12-08, kode tidak berubah):** fungsi `match_detail` diuji di 13 wajah, tidak lulus (kulit foto hanya sedikit lebih halus karena bagian paling tidak rata ada di dekat fitur yang dilindungi). Kode dikembalikan; patch dan laporan di G:.
- **Tahap 1, sumber kesan "tempelan" pada tekstur (2026-12-08, kode tidak berubah):** kulit foto 1,6–1,8× lebih tidak rata terang-gelapnya daripada kulit base di semua ukuran detail, sementara warnanya hampir sama.
- **Tahap 1, audit garis batas tekstur (2026-12-08, kode tidak berubah):** di 13 wajah regresi, warna di batas samping dan bawah sudah menyatu (ΔE 2,8, di bawah variasi wajar kulit foto); yang masih beda adalah pori, kulit base lebih halus. Batas dahi paling beda (ΔE 5,8) tapi jatuh di garis rambut.
- **Tahap 1, hidung ditandai selesai (2026-12-08):** pengguna memilih sisi B di lembar A/B buta, dan B adalah FLAME nyala di 10 dari 13 wajah, termasuk keempat wajah yang terangkat ≥ 2 mm. Model wajah FLAME tetap nyala; untuk wajah seperti Hanif cukup dimatikan per proyek. Kode tidak berubah.
- **Tahap 1, uji hidung FLAME (2026-12-08, kode tidak berubah):** model wajah FLAME mengangkat sisi ujung hidung ≥ 2 mm terhadap kolumela di 4 dari 13 wajah regresi (sampai 4,9 mm), penyebab hidung "V"/bengkok seperti Hanif. Perbaikan direncanakan dulu.
- **Tahap 1, cek telinga dan hidung (2026-12-08, hanya diamati):** 14 wajah HASIL sejak 30 Nov tidak punya noda telinga besar; bintik kecil di bawah cuping Witan dan Zanaga. Hidung tajam Hanif Sjahbandi berasal dari model wajah FLAME, yang mengangkat sisi ujung hidung sampai 5 mm di atas kolumela. Tidak ada kode yang diubah.
- **Poin 2, cek rambut samping melayang Ernesto Valverde (2026-12-08, hanya diamati):** build ulang Mode 2 dengan kode sekarang membuat celah samping lebih besar dari build lama 29 Nov; penyebabnya kubah `conform_nape_to_base` yang diperluas ke puncak kepala pada 2026-12-01. Tidak ada kode yang diubah.
- **Poin 2, S2 run 1: kartu ikut kulit di `conform_nape_to_base` (Mode 0) (2026-12-08, belum di-commit):** rambut melayang turun (02 10,4 → 0,5%), tetapi gagal gerbang: 03/04 masih di atas 3%, siluet depan 05 dan 03 turun, menembus wajah 10 naik. Mode 2 identik per byte. `fit.py` dikembalikan ke `fd4855f`; patch di G:.
- **Poin 2, penyebab rambut melayang (2026-12-08, uji di G:, tanpa perubahan kode):** terbukti dari `conform_nape_to_base`, yang menarik kulit crown depan dan samping tanpa menggeser kartu di atasnya. `fit_hair_shape` penyebab kedua yang lebih kecil.
- **Poin 2, G3 definisi ulang (2026-12-08, alat ukur di G:, tanpa perubahan kode):** ukuran "rambut melayang" tidak lagi tercampur slider volume/top. Baseline Mode 0: maks 18,3%, terutama di depan/samping. Gerbang dikunci pengguna: tiap wajah ≤3%, rata-rata ≤1,5%.
- **Poin 2, S5 run 1: `scalp_match` untuk Mode 2 (2026-12-08, belum di-commit, opsi bawaan mati):**
  - Gagal gerbang bercak botak baru (K2) dan waktu (K5). Pita gelap di leher wajah 09 hilang, tetapi fade samping wajah rambut cepak ikut terhapus (04, 07, 08, 13).
  - Saat opsi mati, output identik per byte dengan `fd4855f`.
- **Poin 2, S5 run 2: `scalp_match` hanya di leher (2026-12-08):** pita leher wajah 09 hilang, tetapi gerbang K1/K2 gagal dan satu varian (wajah 10) memburuk. S5 dihentikan; `fit.py`/`texproj.py` dikembalikan ke `fd4855f`, dan kodenya disimpan sebagai patch di G:.
- **Poin 2, S0 audit baseline (2026-12-08, tanpa perubahan kode):**
  - Cat hantu di bawah rambut hampir tidak ada di Mode 0 (1 dari 13 wajah), tetapi nyata di Mode 2 (5 dari 12 wajah, maksimal 8,3%).
  - Rambut melayang perlu diukur ulang, terpisah dari slider rambut.
- **Uji regresi v2-vault (2026-12-08, tanpa perubahan kode):**
  - `e194212` (mode legacy) dibandingkan `fd4855f` pada 10 foto × 2 mode: tidak ada crash.
  - Siluet depan sedikit turun (median −0,0014 dan −0,0022; satu wajah −0,035), sehingga gerbang skor gagal.
  - Penilaian buta pengguna: setara.
  - Rincian: `ROADMAP_V1_2_PROGRESS.md`.
- **Tahap D, D7: riset tape 3D, kode aplikasi tidak berubah.**
  - Diuji di game: model yang dititipkan di folder wajah hanya bisa mengikuti tulang kepala dan dada, tidak tulang lengan. Tape 3D lewat folder wajah tidak bisa dibuat.
  - Tape tetap 2D seperti sekarang. Rincian dan pilihan untuk nanti ada di `CATATAN_PROGRES_TAHAP_D.md`.
- **Catatan progres baru: `CATATAN_PROGRES_TAHAP_D.md`.** Posisi pengembangan per 2026-12-07, untuk dibawa ke AI lain, lengkap dengan prompt siap tempel.
- **Tahap D, D8: "Bersihkan noda telinga base" di Tab 03 (nilai awal mati).**
  - Menghapus noda gelap kecil bawaan base di telinga dan sekitarnya, misalnya bercak di bawah cuping Witan (base 125037). Lipatan telinga tetap ada.
  - Hanya texel noda yang berubah. Bila opsi mati, atau di luar telinga, tekstur sama byte.
  - Telinga yang tertutup rambut lukis (rambut panjang donor) dibiarkan.
  - Base yang bukan template Konami tidak terpengaruh.
  - Live di 3D, dan proyek lama juga bisa memakainya.
- **Tahap D, D5b: tombol "↔ Mirror Rambut" di Inspektur Generate Massal.**
  - Membalik arah rambut baris yang dipilih, kiri ↔ kanan, seperti Mirror di Tab 03. Preview dan miniface dirender ulang, lalu proyek baris itu diperbarui.
  - **Hanya aktif untuk wajah buatan batch yang belum disentuh.** Tombol mati kalau:
    - cache rambut di work hilang: "Ulang Baris dulu";
    - wajah sudah dibuat ulang di tempat lain;
    - proyeknya disimpan dari Studio: pakai Mirror di Tab 03, supaya editan slider, tekstur, dan warna tidak hilang.
  - Pilihan Non-Rakit/Rakit di Inspektur kini juga dipakai Mirror, jadi yang dibalik adalah varian yang dipilih.
- **Mirror Rambut (Tab 03 dan Batch) kini tetap memberi perapian dari build "Kualitas tinggi".**
  - Sebelumnya, rambut yang dibalik kehilangan dua hal:
    - perapian akhir (rapikan rambut di atas telinga; volume, ekor, dan poni disesuaikan ke foto);
    - fade yang dibaca dari foto samping.
  - Sekarang keduanya diberikan lagi pada rambut yang dulu menerimanya, termasuk varian Rakit. Varian Non-Rakit tetap tanpa perapian, sama seperti saat dibuat.
  - Wajah yang dibuat sebelum versi ini perlu di-generate ulang sekali supaya Mirror-nya ikut dirapikan.
  - Hasil generate tidak berubah: sama byte-nya pada foto uji.
- **Tahap D, D6a selesai: exe rilis kini memilih rambut sama persis dengan versi dev.**
  - `.venv-build` kini memakai onnxruntime 1.24.4, sama dengan versi dev.
  - **Akibatnya, dibanding exe v1.1.0, pilihan rambut Mode 2 berubah di 8 dari 55 foto desain**, dan sekarang sama dengan dev.
  - **Batas ZIP diganti pengguna** menjadi ≤ 438,5 MB, yaitu build tanpa D6a (428,5 MB) ditambah 10 MB. Batas lama 391 MB dihitung dari v1.1.0, sebelum model `faceparse` masuk.
  - **Build ulang lulus semua gerbang:**
    - ZIP 424,3 MB;
    - tanpa DirectML dan tanpa OpenSSL milik Git;
    - lisensi onnxruntime ikut;
    - exe sama dengan dev di 5 foto, dijalankan tanpa Python di PATH.
  - Build rilis final tetap dibuat di akhir Tahap D.
- **Tahap D, D6a: paritas exe diukur; berhenti di gerbang ukuran ZIP, belum dipasang**:
  - **Temuan:** exe v1.1.0 (onnxruntime 1.32.0) memilih **donor rambut Mode 2 yang berbeda dari dev di 8 dari 55 foto** desain.
  - **Dengan onnxruntime 1.24.4, `.venv-build` identik dengan dev:**
    - cosinus DINOv2 1,000000;
    - 0 pilihan rambut atau base yang berbeda;
    - keluaran FP32 berbeda 0.
  - **Exe uji** juga sama dengan dev di 5 foto. Exe itu dijalankan tanpa Python di PATH.
  - **Gerbang ZIP ≤ 391 MB gagal** (426,7 MB). Penyebabnya model `faceparse` (+53 MB) yang masuk setelah v1.1.0: build HEAD tanpa D6a pun 428,5 MB. Sesuai aturan, `.venv-build` dikembalikan ke 1.32.0, dan batas ukuran menunggu keputusan pengguna.
  - **Alat ukur baru:** `dev/ort_parity.py`.
  - **Perbaikan build rilis:**
    - `packaging/build_release.py` kini bisa menulis ke folder lain (`build_release.py G:\...`), karena drive I: hampir penuh.
    - Build tidak lagi membawa DLL OpenSSL milik Git saat dijalankan dari Git Bash, dan berhenti kalau DLL seperti itu masih ikut.
  - **Review `code-reviewer`:** semua temuannya diperbaiki. Antara lain, keluaran yang berisi NaN kini membuat uji paritas gagal, dan folder tujuan build yang relatif kini di-resolve dulu. Vonis paritas tidak berubah.
- **Tahap D, D6a: build rilis tidak lagi diam-diam melewatkan lisensi.**
  - **Masalahnya:** `packaging/build_release.py` mencari lisensi onnxruntime hanya dengan nama `onnxruntime`. Paket yang tidak ketemu dilewati tanpa pesan.
  - **Sekarang:**
    - Nama `onnxruntime-directml` juga diterima.
    - Build berhenti dengan pesan jelas bila paket yang dibundel tidak terpasang, atau tidak membawa file lisensi. Pengecualiannya `flatbuffers`, yang lisensinya sudah tercatat di THIRD_PARTY_NOTICES.
  - **Diuji** di folder sementara dengan semua lisensi `.venv-build` dan satu paket palsu yang tidak ada.
- **Tahap D: pengguna menyetujui rencana akhir bagian besar, dan D6a dimulai.** Sebelum pengukuran pertama, dua rincian syarat paritas ditetapkan:
  - pembandingnya `.venv` di mode CPU, karena exe tidak memakai DirectML;
  - beda keluaran FP32 diukur relatif terhadap skala keluaran model.
- **Tahap D: rencana akhir bagian besar ditulis dan menunggu persetujuan pengguna.**
  - Bagian besarnya: D6a (paritas exe dengan onnxruntime CPU 1.24.4), D5b (Mirror di Batch), D7 (tape lengan), dan D8 (pembersihan telinga).
  - Syarat lulus dikunci sebelum ada data uji.
  - DirectML di exe (D6b) dan penuaan per zona (D9) ditunda.
  - Rinciannya ada di `ROADMAP_V1_2_PROGRESS.md`. Belum ada kode yang berubah.
- **Tahap D, D5a: pilih versi rambut Non-Rakit / Rakit langsung di Inspektur Batch, dan Penuaan tidak lagi terbawa ke batch**:
  - **Tombol versi rambut:** wajah batch yang dibangun dengan "Kualitas tinggi (Dual)" kini menampilkan tombol **Non-Rakit** dan **Rakit (AI)** di Inspektur, sama seperti Tab 03 dan Tab 05.
    - Klik tombol menukar versi di folder kerja baris itu, lalu merender ulang preview dan miniface. Miniface ikut dirender ulang karena export memakainya.
    - Tombol menolak bila batch atau jendela utama sedang menjalankan proses.
    - Baris yang hanya dibangun satu versi tidak menampilkan tombol.
  - **Bug Penuaan:** nilai slider Penuaan di Tab 03 sebelumnya ikut terbawa ke semua wajah batch. Kini batch mengembalikannya ke 0, sama seperti "BUAT FACE OTOMATIS" (keputusan pengguna 2026-12-04).
  - **Uji:** `dev/smoke_gui.py` memeriksa bahwa tombol tersembunyi tanpa dua versi dan muncul bila ada. Uji juga memeriksa bahwa klik menukar `face.fpk` dan mengantrekan render preview di folder proyek yang benar, serta Penuaan 40 di Tab 03 menjadi 0 di batch.
- **Tahap D, D3: thumbnail wajah di Manajemen Penyimpanan**:
  - Tab **Proyek** dan **Work** kini menampilkan ikon wajah 40 px di samping nama. Gambarnya dari `mini_<id>.png`, render kecil yang sudah dibuat saat preview dan ikut tersimpan di setiap proyek.
  - Baris tanpa render tetap tampil seperti dulu, tanpa ikon.
  - Ikon disimpan selama dialog terbuka, jadi mengetik di kotak cari tidak membaca gambar lagi. Render baru tetap terbaca setelah "Muat Ulang".
  - Uji: pemindai menemukan `mini_<id>.png` di proyek dan di `work/` (`dev/test_rakit.py`). Dialog di `dev/smoke_gui.py` menampilkan ikonnya dan tidak memberi ikon bila render tidak ada.
- **Tahap D, D2: pilihan "Jenis rambut" dan "Panjang" kini benar-benar dipakai di AI Hybrid 3D**:
  - **Bugnya:** pemilih topologi Mode 2 (`hairsculpt.pick_best_topology`) tidak membaca kedua pilihan itu. Pilihannya juga disimpan, dan hanya dihitung ulang bila donor Tab 02 berubah. "Panjang" bahkan tidak pernah dikirim ke langkah generate, hanya ke peringkat donor.
  - **Perbaikannya:**
    - Pilihan manual menimpa bacaan foto. "Lurus" mematikan keriting dan gimbal. "Keriting" menyalakan keriting, tetapi bacaan gimbal tetap dipakai karena pilihan itu juga mencakup kepang dan gimbal. "Sedang" dan "Panjang" mematikan cepak. "Pendek" dan "Sedang" mematikan panjang dan diikat. "Panjang" tetap menerima rambut yang diikat ke belakang.
    - Pilihan AI yang tersimpan (`optb_pick`) dan bahan rambut Mode 1 (`ai_material`) kini dihitung ulang saat jenis atau panjang berubah.
    - GUI mengirim kedua pilihan ke generate, ganti rambut, rakit, dan mirror.
  - **Mode Otomatis tidak berubah.** Pada 6 foto uji, hasilnya sama persis dengan versi sebelumnya: donor, mirror, skor, flag, dan 60 peringkat teratas. Uji baru di `dev/test_rakit.py` juga memastikan pilihan manual mengubah flag dan donor.
  - **Uji ujung-ke-ujung:** generate memilih donor 1741. Ganti rambut dengan "Keriting + Panjang" memilih 157724 dengan curly=True. Kembali ke Otomatis memilih 1741 lagi dengan skor sama (0,956).
- **Tahap D, D1: kunci ganda di `lang.py` dirapikan, tanpa mengubah teks yang tampil**:
  - `lang.EN` punya **52 kunci yang ditulis lebih dari sekali** (catatan lama menyebut 23). Python hanya memakai salinan **terakhir**, jadi 54 salinan sebelumnya dihapus. Pada 11 kunci yang nilainya berbeda, teks yang dipertahankan adalah yang selama ini tampil, misalnya "⚡  AUTO GENERATE FACE" dan "Tools".
  - **Bukti tidak ada yang berubah:** `lang.EN` sebelum dan sesudah **sama persis** (1.181 kunci). Akhir baris CRLF dan spasi di akhir baris tetap rapi.
  - Uji mandiri `lang.py` kini **menolak kunci ganda**. Saat diuji dengan salinan yang sengaja diberi kunci dobel, uji itu gagal seperti seharusnya.
- **Tahap C ditutup tanpa fitur baru di aplikasi (2026-12-04)**:
  - Multi-Sudut v2 berhenti di gerbang ukur ulang. Pembaca jenis rambut baru dihentikan oleh pengguna, karena probe linear lebih buruk daripada pembaca lama. Tekstur telinga dari foto samping ditunda. Opsi `hair_multi_view` tetap mati, dan pembaca rambut lama tetap dipakai.
  - **Dibawa ke Tahap D:**
    - paritas DINOv2 INT8 antara exe rilis dan versi pengembangan (keputusan ikal berubah di 1–2 dari 55 foto);
    - pilihan manual "Jenis rambut" yang tidak berpengaruh di AI Hybrid 3D;
    - pembersihan warna dan noda telinga base.
  - 34 foto `Stok Baru` belum dibuka dan masih bisa dipakai sebagai data uji segar.
- **Tahap C, pembaca jenis rambut diuji di set desain (C4b, `dev/hair_reader_eval.py`, `dev/hair_labels_design.csv`; kode aplikasi tidak berubah)**:
  - **Label pengguna** untuk 60 foto lama: L 37, I 14, G 4, X 5. Foto 58 dan 59 adalah gambar tato, jadi tidak diikutkan. Ada **34 foto baru** di `Stok Baru` untuk uji akhir. Foto itu masuk ke lembar label tanpa dibuka.
  - **Pembanding:** pembaca sekarang salah di **6 dari 55** foto desain (macro-recall 0,872). Lima di antaranya rambut lurus yang terbaca ikal, dan satu gimbal yang terbaca ikal. Semua foto ikal terbaca benar. Angka ini menguntungkan pembaca lama, karena ambangnya pernah disetel memakai foto-foto yang sama.
  - **Paritas fitur antar-lingkungan gagal untuk INT8.** DINOv2 INT8 memberi cosinus terendah 0,9914 antara `.venv` (onnxruntime 1.24.4) dan `.venv-build` (1.32.0, dipakai exe rilis), padahal syaratnya 0,999. Gambar masukannya sama persis, sedangkan model FP32 memberi cosinus 1,000000.
    - **Masalah lama yang ikut ditemukan:** probe ikal aplikasi yang sekarang berbeda sampai 0,028 antara versi pengembangan dan exe rilis. Akibatnya, keputusan ikal berubah di 1–2 dari 55 foto.
  - **Probe linear baru** (PCA 16, regresi logistik L2, leave-one-out, ditetapkan sebelum melihat hasil) **lebih buruk** daripada pembaca lama: 9–11 kesalahan, dibanding 6. Syarat lanjutnya ≤ 3 kesalahan, jadi tidak ada yang dipasang. Langkah berikutnya, pelatihan GPU, menunggu keputusan pengguna. Saran Claude: hentikan Target 2.
- **Tahap C, persiapan pembaca jenis rambut (C4a, `dev/hair_label_rubric.md`, `dev/hair_label_sheet.py`; kode aplikasi tidak berubah)**:
  - **Rubrik label:** L lurus/bergelombang, I ikal/afro, G gimbal/kepang, X tidak dinilai. Rubrik menjelaskan batas bergelombang dan ikal, rambut campuran, dan rambut sangat pendek. Label hanya diisi pengguna, tanpa melihat label lama atau hasil aplikasi.
  - **Lembar label:** `label_rambut.csv` (bisa dibuka di Excel) dan lembar gambar kecil bernomor, dibuat di `G:\Penyimpanan\Okarin_TahapC\label`. Folder sumber hanya dibaca. File yang sama di beberapa folder dihitung sekali. Saat dijalankan ulang, label yang sudah diisi tetap ada, dan foto baru ditambahkan di akhir.
  - **Survei:** 101 file di `dev/testset`, `proyek/`, dan `Project Face Mod Studion` ternyata hanya **60 foto berbeda**. Jumlah ini kurang dari kebutuhan rencana, yaitu sekitar 110–130 foto.
  - **Usulan, menunggu persetujuan pengguna:** foto lama dipakai untuk desain, dan uji akhir hanya memakai foto baru. Alasannya, ambang `curl_ratio` pernah disetel memakai foto-foto lama itu. Ambang G1–G5 tidak berubah.
- **Tahap C, Multi-Sudut v2 diukur ulang di HEAD (C1, `dev/mv_ablation.py`): gerbang BERHENTI, opsi tetap mati, kode aplikasi tidak berubah**:
  - Keempat lembar `4 Sisi` (Betinho, Julian Guevara, Matheus Blade, Pablo Oliviera) dipecah, lalu di-generate ulang dengan kode HEAD di `G:\Penyimpanan\Okarin_TahapC\mv`. Ketiga bagian opsi `hair_multi_view` dinyalakan satu per satu lewat patch di proses terpisah:
    - A: fade dari foto samping;
    - B: dorongan 3D "Pillar 3";
    - C: pahat rambut belakang 180°.
  - Ukurannya sama dengan penilai aplikasi: siluet depan memakai `rakit.judge_compare`, dan skor samping/belakang memakai rata-rata `rakit.view_scores`. Build mati yang diulang memberi angka persis sama, dan A+B+C lewat patch sama persis dengan aplikasi asli.
  - **Hasil Non-Rakit dengan donor tetap:**
    - Hanya B yang menaikkan skor samping/belakang ≥ 0,02, yaitu Julian +0,046 dan Matheus +0,042. Tetapi di kedua wajah itu siluet depan turun −0,085 dan −0,031.
    - Di Betinho dan Pablo, B hampir tidak menambah skor samping/belakang (+0,012 dan +0,007).
    - A dan C hampir tidak berpengaruh (paling besar +0,015).
  - **Hasil Kualitas tinggi:** siluet depan turun di keempat wajah (−0,010 sampai −0,053), sedangkan skor samping/belakang naik +0,010 sampai +0,028.
  - **Gerbang C0** mewajibkan minimal satu kenaikan ≥ 0,02 yang tidak menurunkan siluet depan lebih dari 0,01. Syarat itu tidak terpenuhi, jadi **Target 1 dihentikan**. Perbaikan 1.1–1.3 tidak dikerjakan, dan set 4 Sisi baru tidak diperlukan untuk Tahap C.
- **Tahap C — rencana disetujui, kriteria dikunci (C0; belum ada perubahan kode)**:
  - Draf dibuat `planner` dan dicek Claude ke kode. Gemini mengkritik lewat `agy --mode=plan` (2 panggilan), kritiknya dicek ke kode, lalu pengguna menyetujui rencana akhir. Rinciannya ada di `ROADMAP_V1_2_PROGRESS.md`, bagian "Detail Tahap C — Rencana yang Disetujui".
  - **Ruang lingkup diperkecil:**
    - **Multi-Sudut v2 dikerjakan pertama.** Langkahnya dimulai dengan ukur ulang di HEAD pada 4 lembar 4 Sisi.
    - **Pembaca rambut hanya 3 kelas** (lurus, ikal, gimbal), dengan label foto asli dari pengguna. Fade, tinggi mahkota, poni, dan 5 kelas tidak dikerjakan.
    - **Tekstur telinga dari foto samping ditunda.**
  - **Kriteria uji akhir dikunci sebelum datanya dibuat:**
    - **Multi-Sudut:** F1 sampai F4. Siluet depan maksimal turun 0,01 per wajah dengan median ≥ 0, skor samping/belakang naik ≥ 0,02 dan membaik di 4 dari 6 wajah, ada penilaian tanpa tahu mana yang opsi hidup, dan hasil sama persis saat opsi mati.
    - **Pembaca rambut:** G1 sampai G5. Kesalahan turun ≥ 40% dengan macro-recall ≥ 0,70, tidak ada penambahan salah baca lurus→ikal atau gimbal, minimal 6 donor terpilih berubah dan menang 2/3 di A/B tanpa tahu mana yang baru, ≤ 50 ms, dan hasil sama persis saat opsi mati.
  - Data besar disimpan di `G:\Penyimpanan\Okarin_TahapC`, karena drive I: hanya tersisa ±2 GB. `.venv-train` (torch 2.6 + CUDA) ditambahkan ke daftar lingkungan di roadmap, tetapi hanya dipakai kalau probe linear gagal dan pengguna menyetujui.
  - **Bug lama yang ditemukan, belum diperbaiki:** pilihan manual "Jenis rambut" tidak dibaca `pick_best_topology`, jadi tidak berpengaruh di AI Hybrid 3D.
- **Tahap B — Face-Parsing 512×512 ONNX (`faceparse.py`, `ears.py`, `texproj.py`, `hairsculpt.py`, `dev/get_faceparse_model.py`, `packaging/facebuilder.spec`, `packaging/THIRD_PARTY_NOTICES.txt`)**:
  - Menambahkan [faceparse.py](faceparse.py) berbasis BiSeNet ResNet18 512×512 CelebAMask-HQ 19 kelas (`models/faceparse/resnet18.onnx`, 50,7 MB, diunduh via `dev/get_faceparse_model.py`, otomatis dibundel ke rilis) berjalan di **DirectML GPU (`20,4 ms` di RTX 3060 Ti — `4,00×` lebih cepat)** maupun **CPU (`81,4 ms`)** dengan cache LRU per-gambar & fallback mulus bila model tidak ada.
  - **Filter Anting Eksterior di `ears.py`**: memakai kelas eksplisit `L_EAR`/`R_EAR`/`EARRING` 512×512 untuk membuang anting yang menonjol ke luar kontur (`max(fp_er) >= 0,78` dan menyentuh `back > 0,45`) sebelum & sesudah GrabCut — memperbaiki kasus gagal Julian (anting hoop emas terpotong bersih `-2,4 mm`) & Gabriel (kedua anting kotak berlian terpotong bersih `-1,8 / -9,0 mm`) dengan **0% false-positive** pada telinga polos ber-kilap cahaya (Teja `+0,00 / +0,00 mm`) maupun stud kecil di dalam cuping.
  - **Penyempurnaan Masker Rambut/Kulit 512px (`faceparse.refine_hair_skin`)**: menghapus kebocoran rambut buram 256px MediaPipe di atas dahi/pelipis/telinga/alis polos dan menyingkirkan anting dari `texproj.photo_mask()` & `hairsculpt._detect_photo_skin_fade()`.
  - **Verifikasi**: seluruh 10 eksekusi tes di 3 lingkungan lulus 100% (`.venv` DirectML `test_rakit.py` 28/28 + `test_ear_shape.py`; `.venv-build` CPU fallback 7/7 suite termasuk `smoke_gui.py` 28/28; Global Python 3.14 `smoke_gui.py` 28/28).
- **Tahap A — Fondasi Akselerasi GPU Universal DirectML + Fallback CPU Otomatis (`ai_device.py`, `depthface.py`, `peshair.py`, `peshair_infer.py`, `hairsculpt.py`, `hairmatch.py`, `gui.py`, `batch.py`, `lang.py`, `packaging/facebuilder.spec`)**:
  - Menambahkan modul ringan [ai_device.py](ai_device.py) (0 import berat di tingkat atas, aman di GUI & Python global) untuk menjalankan sesi ONNX FP32/FP16 (`Depth Anything V2`, `PES-HairNet`, serta model 512×512 mendatang) di GPU Windows (NVIDIA, AMD Radeon, Intel) lewat `DmlExecutionProvider` dengan **fallback otomatis ke CPU** saat inisialisasi maupun bila terjadi error driver saat *runtime*.
  - Mengunci model terkuantisasi dinamis int8 (`dinov2_small_q.onnx`) di CPU (`allow_gpu=False`, ~22 ms) agar bebas crash native `0xC0000005` DirectML, menyatukan sesi `Depth Anything V2` antara `depthface` & `peshair` (hemat ~94 MB RAM/VRAM), serta menyerialisasi panggilan GPU lewat global `_DML_LOCK` (menghilangkan `0x887A0006 DXGI_ERROR_DEVICE_HUNG` saat 4-thread paralel).
  - Menambahkan pilihan **Akselerasi AI (GPU / CPU)** (`Otomatis DirectML` / `CPU saja`) + indikator deteksi GPU instan (`winreg`, `< 1 ms`) di **Tab 07 Pengaturan** yang langsung meneruskan `OKARIN_GPU` ke `PersistentWorker`, `BatchDialog`, dan proses CLI lain (lengkap EN i18n).
  - **Benchmark RTX 3060 Ti vs CPU**: `depthface.predict` `446,3 → 122,1 ms` (**`3,66×`**), `peshair_infer.predict_groom` `473,1 → 154,6 ms` (**`3,06×`**), stress-test 4-thread paralel `2.142 → 787 ms` (**`2,72×`**, 0 crash), paritas numerik `max_abs <= 2e-6` (`cos = 1.000000`).

## `v1.1.0` (2026-12-04) — Dual-Mode AI Hybrid 3D & Rakit (~40% Lebih Cepat), Bundled Skin + Sports Tape 3D, Penuaan/Keriput 3D, Manajemen Penyimpanan, Auto/Manual Mirror Rambut & Bentuk Telinga Foto

- **Penuaan Wajah / Keriput 3D (`aging.py`, `texproj.py`, `texedit.py`, `fit.py`, `viewport.py`, `gui.py`, `lang.py`)**:
  - Menambahkan slider live **Penuaan / keriput (%)** (`0–100%`) di **Tab 03 → Tekstur** (`Warna kulit (Live)`) untuk menuaan tekstur wajah secara realistis walaupun foto asli mulus/muda.
  - Mensintesis *heightfield* keriput anatomis UV Konami (garis ekspresi dahi melengkung M, garis kerut glabella "11", *crow's feet* sudut mata, kantung & lekuk bawah mata, lipatan nasolabial senyum + bantalan pipi, garis marionette, lipatan dagu/leher, serta pori mikro matang) dengan masker pengecualian ketat agar mata, bibir, lubang hidung, rambut, alis, dan jenggot tetap bersih 100%.
  - Menerapkan bayangan *CIELAB skin-tone adaptive* pada `face_bsm_alp.ftex` sekaligus relief tangen 3D Sobel pada `face_nrm.ftex` (mendukung normal map standar RGB maupun Konami DXT5nm AG-packed) secara non-destruktif dari `nrmraw_<id>.png` — live seketika di viewport 3D PBR, sinkron di kanvas 2D Tab 04, ikut tersimpan saat *Save/Open Project*, dan di-reset otomatis saat *Generate Otomatis* pemain baru.
- **Manajemen Penyimpanan — Hasil, Work & Proyek (`storage_mgr.py`, `gui.py`, `lang.py`)**:
  - Menambahkan dialog **Manajemen Penyimpanan (Proyek / Work / Hasil)** yang dapat dibuka dari **Menu File** (`Ctrl+Shift+M`), **Tab 06 Pasang ke Game** (`Kelola Hasil / Work / Proyek…`), dan **Tab 07 Pengaturan**.
  - Menampilkan ringkasan total ruang disk (`proyek\`, `work\`, `HASIL\`), kotak pencarian nama/ID/file, 3 tab terpisah dengan sortir ukuran numerik, centang multi-pilih untuk **Hapus Terpilih**, **Buka Folder**, **Tampilkan di Explorer**, **Muat Proyek** (klik tombol atau klik ganda baris), serta tombol 1-klik **Bersihkan Cache & Temp** di tab Work (`hq_hair_*`, `debug_*`, `work/photos`, `prehair_*.pkl`) tanpa menyentuh proyek tersimpan atau hasil export.
  - Dilengkapi pagar keamanan *path-jail* ketat (menolak path di luar 3 folder aman atau folder root), penanganan atribut *read-only* Windows, peringatan bila menghapus ID yang sedang aktif di editor, serta blokir saat proses generate sedang berjalan.
- **Audit Pra-Rilis `v1.1.0` & Perbaikan Tambahan (`packaging/facebuilder.spec`, `texedit.py`, `gui.py`, `storage_mgr.py`)**:
  - Menambahkan modul `rakit`, `ears`, `aging`, dan `storage_mgr` ke `packaging/facebuilder.spec` sehingga seluruh 51/51 modul lokal *runtime* terkemas utuh di exe rilis (`OkarinFaceGenerator.exe` & `OkarinFaceGeneratorWorker.exe`).
  - Memperbaiki `texedit.bake()` agar selalu meneruskan `convert=True` saat menulis `face_bsm_alp.ftex` & `face_nrm.ftex` (mencegah error bila template FTEX memakai format BC7/11).
  - Menambahkan `'aging'` ke daftar reset per pemain di `gui.py` (`generate_auto()`) agar nilai keriput pemain sebelumnya tidak bocor ke pemain baru, serta menambahkan proteksi *busy-guard* & hapus *read-only* Windows di `storage_mgr.py`.
  - Memverifikasi 0 kebocoran bahasa Indonesia di mode EN pada `MainWin`, `StorageManagerDialog`, dan `BatchDialog`, protokol IPC `worker_daemon.py`, serta seluruh 8 rangkaian tes (`lang.py`, `test_skin_tex.py`, `test_rakit.py` 26/26, `test_sweep.py`, `test_ears.py`, `test_ear_shape.py`, `smoke_gui.py` 27/27 di `.venv-build` dan Python global 3.14).

- **Tekstur Wajah, Kemiripan, Mata, Alis & Pembersihan Garis Rambut (`library.py`, `texproj.py`, `fit.py`, `portrait.py`, `hair.py`, `hairsculpt.py`)**:
  - **Seleksi Base & Tekstur Kulit v2 (`library.py`, `texproj.py`)**:
    - `pes_skin_target()` kini mengompresi kroma (`C*`) sambil mempertahankan 75% sudut *hue* kulit asli (`LCh`), menjaga warna sawo matang/zaitun Asia Tenggara tetap natural tanpa kemerahan seperti kulit Eropa, sekaligus menjaga kulit Eropa & Afrika tetap akurat.
    - `match_tone(..., clamp_std=True)` mencegah tekstur foto menjadi datar/pucat, `dampen_specular_glare()` meredam kilap flash studio tanpa mengaburkan pori gelap, `flatten_base_interior()` meratakan bercak pipi/dahi bawaan base, `multiband(levels=4)` menjaga peralihan ketat di tepi luar, dan default `DEFAULTS['base_color'] = 5`.
    - `library.py` menambah `base_tex_badness()` (`base_quality.json`), tie-breaker visual wajah dalam DINOv2 (`face_vis.npz`, bobot `0.035`), deteksi janggut 2D penuh pada base (`full_beard_2d` di `eye_metrics()`), dan penolakan base bermata tenggelam/terlukis (`scl_ipd2 < 1.15`).
  - **Kemiripan Wajah & Perbaikan Mata (`fit.py`, `texproj.py`, `portrait.py`)**:
    - Auto warna iris dari foto (`texproj.photo_iris_color()`, crop 56% tengah iris) di `fit.eye_color()` & `portrait._eye_texture()` (saat slider iris = 0, menjaga batas sklera `0.45 rad` tetap identik dan tidak mengganggu override manual Tab 03).
    - Pass presisi `refine()` XY-only pasca-FLAME diperluas ke mata, bibir, alis, hidung, serta kontur pipi/rahang halus (`soft`, foto frontal) dengan guard kedalaman hidung yang lebih lega.
    - Perbaikan mata v5: menghapus clamp Z bola mata kiri/kanan yang sebelumnya mendorong bola mata menembus kelopak bawah (Beckham/Saddil) dan menggantinya dengan pengecekan jarak 3D kulit kelopak bawah per mata; menambah penghalusan lengkung kelopak & *split-hemifield orbital cushioning* (`_smooth_cushion_eyes`) + profil penutupan anatomis 85% atas / 15% bawah di `match_lids()` sehingga kelopak bawah tidak lagi bergerigi/terlipat *backfacing* (Hanif/Dedik); serta *hole-fill* di `texproj.eyelid_zone()` sambil tetap mempertahankan lipatan kelopak atas foto.
  - **Pembersihan Jambang Depan Telinga, Halo Garis Rambut & Perbaikan Alis Panjang (`hair.py`, `texproj.py`, `hairsculpt.py`)**:
    - `hair.transplant()` kini membersihkan sisa jambang RGB-only (`alpha = 0`) bawaan base berjanggut di depan telinga pada wajah bersih/goatee (Dedik/Marukawa), dilindungi mask 3D telinga (`shape.ear_points`).
    - `lift_around()` & `flatten_base_interior()` memakai *skin-only normalized blur* (mengecualikan rambut alpha & RGB gelap) agar tidak memunculkan halo putih sepanjang garis rambut, dan `hairsculpt._clear_uncovered_hairline_paint()` dibatasi ke dahi depan (`<= 0.85 × fh_half`, `out_facing > 0.55`) agar tidak melubangi garis rambut pelipis.
    - Memperbaiki regresi ujung alis panjang terpotong sejak `v0.1.7-beta` (laporan Juan Rengifo): `texproj.photo_mask()` melindungi alis dari erosi `shrink`, `texproj.project()` menjaga jangkauan sudut tulang alis (`lo <= 0.08`), `hair.hair_zone()` mundur melewati `brow_half + 8 mm` di ketinggian alis, dan `hair.transplant()` melindungi alis foto pemain (`target_brow_prot`).
  - **Rambut Bleached/Platinum & Anti-Glitch Tekstur *Face-Shell* (`hairmatch.py`, `texproj.py`, `rakit.py`)**:
    - `hairmatch.photo_features()` kini membatasi `buzz_mix` pada rambut gelap/sedang (`p50 < 140`, `p75 < 170`) sehingga rambut pendek *bleached* putih/platinum (seperti MV `30898`) tidak lagi salah terbaca sebagai cokelat tua, dan `recolor_to()` memakai `hair_grey` untuk warna perak/platinum bersih.
    - `texproj.recolor_hair_texture()` melakukan *bleed* warna rambut ke piksel transparan (`alpha < 12`) sebelum recolor pada tekstur rambut *face-shell* Konami (~12% library seperti `45300`/`106628`) sehingga kulit dahi transparan tidak pernah meledak jadi kilatan emas/putih di tepi garis rambut.
    - `rakit.judge_score()` menambah penjaga kecocokan warna rambut khusus foto berambut terang/platinum (`L* > 56`, nol efek pada rambut gelap).
  - **Perbaikan Rambut In-Game (`fit.py`, `texedit.py`, `hair.py`, `hairsculpt.py`, `hairmatch.py`, `rakit.py`)**:
    - `fit.hair_cards_plain()` + `texedit.bake_hair()` mengonversi mesh rambut non-janggut `fox_hair_transfer_mat` → `fox_hair_mat` setiap kali warna rambut diubah (*bleach*/dye/ombre/edit Tab 04), mencegah kartu rambut 3D tercampur/bertabrakan dengan warna scalp 2D `face_bsm_alp` di Fox Engine PES 2021 (~37,5% donor Konami seperti `143428` pada MV `30898`).
    - `hairsculpt._mirror_fmdl_inplace()` kini ikut membalik `u → 1 - u` pada `UV0` (`fox_skin_mat` / `fox_head_shell`) dan `UV1` (`fox_hair_transfer`, menekan error seam UV kubah dari `0.6456` → `0.0005`), menyembunyikan shell alis asimetris ber-bone sisi berlawanan, dan jalur `transplant_universal(mirror=True)` kini memakai `hair._blend_donor_scalp()` yang sama dengan non-mirror (membersihkan sisa alis/jambang donor & membalik kanal X `face_nrm`).
    - Penjaga clearance mahkota atas (`>= 2.2 mm` vertex / `2.0 mm` sentroid relatif `sd0`) di `hairsculpt.sculpt_to_photo()` & `rakit._scale_volume()` mencegah kartu 3D pendek ditekan rata hingga memotong tengkorak.
    - `rakit.is_face_shell_buzz()` mendeteksi tekstur *face-shell buzz* Konami (`106628`/`45300`) secara kebal recolor lewat `hairraw_*` + rasio shell/anisotropi alpha, dan `scalp_grey` dibatasi `<= 20` untuk potongan 3D non-buzz agar pelipis fade tidak bernoda abu-abu (Rakit pada MV kini memilih rambut sisir 3D asli `122827` dengan fade gelap natural, bukan buzz gepeng `106628`).
  - **Perbaikan 4 Artefak QC Non-Rakit (`fit.py`, `hairsculpt.py`, `hair.py`)**:
    - `fit.conform_nape_to_base()` menyelaraskan arah deformasi Zona 1 & Zona 2 (botak: dua arah mengikuti kubah bulat base; berambut: tarikan keluar `-Z` leher bawah mereda mulus sebelum *occiput* sehingga tidak pernah membentuk tonjolan lancip di belakang kepala seperti `ts_botak_bald`).
    - `hairsculpt._apply_photo_skin_fade()` memperpanjang batas bawah `in_back_nape` ke `ear_y - 135..112 mm` sehingga rambut tengkuk rendah donor (seperti `144063` pada `ts_b5a7_fadebeard`) ter-fade tuntas tanpa menyisakan pita kotak abu-abu.
    - `fit.clean_orphaned_nape_band()` kini memeriksa `hair_mask < 0.06` (`>= 4` bin = 10 mm) serta interpolasi/bobot melingkar halus antar-irisan sudut agar ujung V tengkuk cokelat muda (seperti `141492_M` pada `ts_borsani_curly`) tidak terpotong tangga vertikal di garis tengah.
    - `hairsculpt._clear_uncovered_hairline_paint()` & `_protect_bare_forehead_skin()` mengganti batas boolean `|x - cx_fh| < 0.85 * fh_half` dengan *smoothstep feather* horizontal, dan `hair.hair_zone()` melandaikan `lat_min` dari `brow_y + 5..12 mm` (tetap melindungi 100% ujung alis panjang seperti Juan Rengifo) tanpa meninggalkan segitiga cat rambut base lama di sudut pelipis (seperti `pr_syahrul` pada base `141308`).
  - **Percepatan Generate & Dual-Mode Pilih Hasil Non-Rakit vs Rakit (`ftex.py`, `fit.py`, `rakit.py`, `hair.py`, `hairsculpt.py`, `hairmatch.py`, `landmarks.py`, `gui.py`, `lang.py`)**:
    - `ftex.fast_mode()` menyimpan `.ftex` sementara sebagai `fmt=0` lossless (~4 ms vs ~1,6 d DXT5) selama tahap post-hair & kandidat Rakit, lalu `ftex.finalize_dir()` meng-encode DXT5 PES 2021 *full-mip* **1× secara paralel** di akhir output final.
    - `fit.finish_hair_best()` langsung mempromosikan kandidat pemenang (`_promote_candidate`) tanpa rebuild dari nol, memakai `ThreadPoolExecutor` *zero-spawn* (berbagi `base`/`field`/model TFLite dengan *lock* aman di `hairmatch.py` & `landmarks.py`), caching `hair.hair_zone()` + `hairsculpt._face_skin_bake()`, percepatan `hair.match_skin()` low-freq di 256 px, dan cache render di `rakit.shape_to_photo()` — memangkas waktu AI Hybrid 3D Dual-Mode Witan dari **`86,5 d` → `52,3 d`** (~40% lebih cepat, *overhead* Rakit turun **2,5×** dari `+52,6 d` → `+20,9 d` dengan 8 kandidat penuh tetap utuh!).
    - **Dual-Mode Non-Rakit + Rakit di GUI (`gui.py`, `fit.py`, `lang.py`)**: saat AI Hybrid 3D (`hair_rb=1`) selesai dengan hasil Rakit berbeda dari Non-Rakit, keduanya disimpan otomatis (`_variants_<id>/` + `variants_<id>.json`, biaya tambahan `0 d`) dan tampil sebagai kartu pemilih instan di **Tab 05 Preview** & **Tab 03 Rambut** (klik untuk mengganti langsung di viewport 3D, Editor Tab 04, Preview & Export; ikut tersimpan saat *Save/Open Project*; lengkap terjemahan EN).
  - **Perbaikan 5 Bug Lapangan & Laporan User (`gui.py`, `ftex.py`, `make_test.py`, `rakit.py`, `beard.py`, `body.py`, `lang.py`)**:
    - **Dual-Mode Switcher `ModuleNotFoundError: No module named 'matplotlib'` (`gui.py`)**: mengganti `import fit` dengan helper stdlib murni `_switch_work_variant()` agar klik ganti Non-Rakit/Rakit di proses GUI & exe rilis tidak pernah mengimpor modul pipeline (`beard`/`matplotlib`/`mediapipe`).
    - **FTEX 64KB chunk `AssertionError: (983040, 1048576)` (`ftex.py`)**: `read_mip0()` kini menangani *u16 overflow* (`usize/csize == 0` berarti `65536` byte pada tekstur 16-chunk 1MB buatan FtexTool/Konami) serta menghormati flag bit `0x80000000` (*uncompressed*) dan memunculkan `ValueError` rapi bila file benar-benar korup.
    - **`face.fpk points at 2 texture folders` (`make_test.py`, `rakit.py`)**: `make_test.retarget()` kini menormalkan seluruh variasi folder tekstur donor (`pes15`, `sourceimage/`, `pelomarkg/`, `tee/`, *missing slash* `/real138171/`, maupun *backslash* `\`) ke satu path kanonik `/Assets/pes16/model/character/face/real/<id>/sourceimages/` (dan common ke `pes16/model/character/common/sourceimages/`).
    - **`Making beard presets failed` (`beard.py:612 _tile` broadcast `(96,76)` vs `(96,96)`)**: menambahkan `borderType=cv2.BORDER_CONSTANT, borderValue=0` pada `cv2.erode()` + guard batas potongan ketat agar masker jenggot yang menyentuh tepi UV tidak pernah memotong patch lebih sempit dari `patch` (dan `library_pattern()` menangkap `AssertionError` jika ada FTEX rusak).
    - **Tab 07 `Fetch arm & thigh models` (`body.py`, `gui.py`, `lang.py`)**: `body.fetch_models()` & `_sider_packs()` kini otomatis mencari `sider.ini` & folder `Data/*.cpk` di dalam folder pilihan maupun hingga 3 tingkat folder induknya (sehingga bila user memilih subfolder seperti `eFootball PES 2021/livecpk/Faces`, game `Data` tetap ditemukan otomatis), serta melengkapi terjemahan EN untuk dialog peringatan gagal ambil model.
  - **Bundled `library\skin` + Aksesoris 3D Sports Tape / Perban Tangan & Kinesio Tape Kaki (`body.py`, `tape.py`, `gui.py`, `tex_editor.py`, `icons.py`, `lang.py`, `packaging/facebuilder.spec`)**:
    - **Bundled Skin & 3D Body Models (`body.py`, `gui.py`, `packaging/facebuilder.spec`)**: menyertakan `common_package.fpk` (6 model 3D `arm`, `hand_l`, `hand_r`, `thigh_short/middle/long`) + 5 template kulit bersih (0% tato, 2048×2048: `arm_light/dark`, `thigh_light/medium/dark`) langsung di `library\skin\` (otomatis ikut ke `_internal\skin\` saat build PyInstaller) sehingga kulit lengan/paha yang diselaraskan ke warna wajah & preview 3D langsung aktif tanpa perlu set folder game/Fetch, lengkap dengan indikator status aktif otomatis di **Tab 07 Pengaturan** (tombol *Fetch* tetap tersedia sebagai override patch Sider opsional).
    - **Aksesoris 3D Sports Tape / Perban Tangan & Kinesio Kaki di Tab 04 (`tape.py`, `gui.py`, `tex_editor.py`, `icons.py`, `lang.py`)**: generator prosedural berbasis peta texel 3D mesh PES asli (`A` di toolbar kiri Tab 04 atau tombol cepat pada panel Layer saat mengedit Lengan/Paha) dengan *heightfield 3D cloth lighting* (normal relief arah atas, lipatan silang multi-lapis, kerutan tarik kain anisotropis, *crevice AO* dalam, *bevel* tepi tebal, *matte cotton fiber scatter* anti-tampilan cat/neon, serta bayangan jatuh tegas ke kulit), pilihan sisi (`Kanan / Kiri / Keduanya`), slider lebar, 8 warna katun matte cepat + custom RGB, pengingat *Thighmod* untuk `thigh_bsm`, dan pemasangan pada **layer terpisah non-destruktif** (aman digabung dengan tato & bisa menumpuk beberapa tape sekaligus):
      - **Lengan & Tangan (`arm_bsm`)**: `Wrist Tape` (pergelangan), `Hand & Thumb Wrap` (gaya Benzema/Suarez), `Full Palm / Boxer Wrap` (pergelangan + telapak sampai buku jari, jempol bebas), dan `Finger Tape` (pilih kombinasi 5 jari + gaya 1 Ring / 2 Ring).
      - **Paha & Lutut (`thigh_bsm`)**: `Knee X-Wrap` (kinesio silang melingkari tempurung lutut), `Thigh Y-Strip` (pita Y/V paha), dan `Dual Vertical Strip` (2 pita paralel paha/lutut).
  - **Peningkatan Auto-Mirror Rambut & Opsi Manual Mirror Rambut (`hairsculpt.py`, `fit.py`, `texproj.py`, `gui.py`, `lang.py`)**:
    - **Auto-Mirror Lebih Akurat (`hairsculpt.py`, `fit.py`)**: memperbaiki bug pergeseran 1 bin pada `top_prof_flip`/`bot_prof_flip`/`m32_flip`/`f32_flip` di `pick_best_topology()` lewat `_flip_x_center()` yang mencerminkan tepat di garis tengah wajah `x = W/2` (menghilangkan penalti palsu `-0.25` terhadap donor mirror di bank 6.093 rambut), mengerosi tepi luar siluet pada `hairsculpt.sweep()` agar arah helai dalam tidak tertutup gradien tepi luar, dan menambah konsensus 3-sinyal `hair_direction()` + `should_mirror_hair()` (arah sisiran helai + asimetri massa mahkota kiri/kanan + sudut belahan dahi kiri/kanan) yang kini otomatis membalik rambut belah samping seperti Edoardo Zanaga (`153710 → 153710_M`) tanpa memicu false-flip pada rambut simetris.
    - **Manual Mirror Rambut (`gui.py`, `fit.py`, `texproj.py`, `lang.py`)**: menambah pilihan **Arah rambut** (`Otomatis (ikut foto)` / `Asli donor` / `Mirror (kiri ↔ kanan)`) + tombol instan **`↔ Balik`** di **Tab 03 → Rambut** serta tombol cepat **`↔ Mirror Rambut`** di **Tab 05 Preview**, didukung subcommand cepat `fit.py mirror` yang langsung membalik rambut aktif (Non-Rakit, Rakit, rakitan 2-bagian, maupun Donor Library) tanpa regenerate ulang seluruh wajah sekaligus menyinkronkan snapshot Dual-Mode (lengkap EN i18n).
    - **Bentuk Janggut 2D Alami / Anti-Mengotak (`beard.py`, `fit.py`)**: mengganti mask *goatee* kotak Kartesian `|x - cx| < 1.1*half` di bawah dagu dengan kontur anatomis elips/U-taper 3D `_goatee_chin_envelope()` yang mengikuti lebar janggut dagu foto asli, melengkung meruncing halus ke bawah dagu (~27 mm dengan gelombang organik tepi & *feathering* helai tanpa memotong leher secara rata), melunakkan lengkung batas leher bawah (`neck_depth`) untuk *goatee* maupun janggut penuh, serta mengganti dilasi mask preset persegi (`np.ones`) di `fit.py` menjadi dilasi elips kontinu `cv2.MORPH_ELLIPSE` yang lembut.
    - **Perbaikan Rambut Non-Rakit & Rakit Marukawa / Anti-Inversi UV-X, Anti-Headband 3D & Anti-Crash Thread (`hair.py`, `hairsculpt.py`, `fit.py`, `rakit.py`, `peshair.py`, `raster.py`, `worker_daemon.py`)**:
      - `hair.correspondence()` & `hair.head_field()` (serta jalur mirror di `hairsculpt.transplant_universal()`) kini memverifikasi arah sumbu-X 3D terhadap UV (`corr_x > 0.5`) — mencegah donor modifikasi ber-UV terbalik horizontal (`u → 1 - u`, seperti `121433` di Garuda Patch) membalik seluruh mesh rambut 3D dari dalam ke luar (`±120 mm`) menjadi kerucut cacat/berlubang, dan langsung mengalihkannya ke transplantasi geometri 3D `_align_points_360` yang bersih (`0.555 → 0.777` bila dipaksa).
      - `hairsculpt._detect_photo_skin_fade()` kini menerima ketebalan sisi 3D PES-HairNet (`pred_los`) untuk melindungi potongan sisi tebal berpelipis penuh (`pred_los >= 6 mm` & `dh_mid >= 0.48`, seperti *two-block* Taisei Marukawa `8.5 mm` & Alex Castiello `10.5 mm`) agar tidak lagi salah dikira *mid skin-fade* tanpa mengubah 100% pemain *fade* asli (Witan, Julian, Syahrul, Dedik, Peralta, Beckham, `b5a7`, Borsani).
      - **Filter & Stripper Headband 3D Geometris (`hairsculpt.py`, `fit.py`)**: menambah detektor hoop headband 3D berbasis geometri planar (`_has_3d_headband()` / `_find_3d_headband_drops()`: `dx >= 135 mm`, `flat <= 0.14`, kolom UV sempit `du <= 0.16 × dv >= 0.80`, *solid alpha* `>= 0.32`) yang memfilter donor ber-headband (`16100`, `128892`, `122522`) dari pool Rakit sekaligus menghapus hoop 3D-nya bila dipaksa manual, serta memperbaiki *false positive* `_has_separate_headband_mesh` pada `fox_hair_transfer_mat` (`126861`) & menaikkan batas `_detect_photo_headband_free` (`6.5 → 9.5`) agar donor bersih (Marukawa `126861`, Witan `103036`, Beckham `170377`) tidak terbuang.
      - **Perbaikan Crash Acak `0xC0000005` pada Worker Paralel Rakit (`fit.py`, `worker_daemon.py`, `rakit.py`, `peshair.py`, `raster.py`)**: mengunci `OPENBLAS/OMP/MKL_NUM_THREADS=1`, menyetel `cv2.setNumThreads(1)` selama `ThreadPoolExecutor` di `rakit.build_candidates()`, serta menambah *lock* thread pada ONNX DINOv2 (`peshair._dino_lock`) dan cache `raster._UV_BAKE_LOCK` (QC 6/6 pemain Dual-Mode penuh lolos 0 crash: Marukawa `NR 126861 0.710 / RK 134688 0.814`, Castiello `0.641 / 0.697`, Witan `0.824 / 0.856`, Syahrul `0.756 / 0.805`, Beckham `0.658 / 0.749`, Borsani `0.562 / 0.661`).
    - **Bundel Kulit & Model 3D Lengan/Paha Bawaan (`body.py`, `packaging/facebuilder.spec`)**: `body.py` kini otomatis membaca tekstur kulit polos (`arm_light.ftex`, `arm_dark.ftex`, `thigh_light.ftex`, `thigh_medium.ftex`, `thigh_dark.ftex`) dan model 3D (`common_package.fpk`) dari `library\skin\` (serta `_internal\skin\` saat di-compile exe lewat `facebuilder.spec`), lalu tetap menyesuaikan warna kulit otomatis (`body.skin_texture()`) mengikuti wajah setiap pemain — memudahkan user baru & user PES 2021 Steam terenkripsi tanpa wajib klik *Fetch* atau scan ribuan folder (tetap memprioritaskan `<lib>/body_models/` bila user melakukan *Fetch* dari patch Sider sendiri).
  - **Verifikasi**: 6/6 QC Dual-Mode penuh (Marukawa/Castiello/Witan/Syahrul/Beckham/Borsani, 0 crash, 0 headband, 0 regresi), 20-pemain audit retrieval/fade, QC janggut 2D/3D, & QC keriput 3D (`0/35/65/100%`) terverifikasi bersih visual; semua 7 suite tes + global Python 3.14 lulus (`lang.py`, `dev/test_skin_tex.py` 11/11, `dev/test_rakit.py` 26/26, `dev/test_sweep.py`, `dev/test_ears.py`, `dev/test_ear_shape.py`, `dev/smoke_gui.py` 27/27). Siap rilis `v1.1.0`.

- **AI Hybrid 3D v2 + Rakit Rambut (aktif default `hair_rb=1`; status: *milestone sementara — ditandai masih butuh penyempurnaan lanjutan*)**:
  - **Fondasi & Retrieval (`hairsculpt.py`, `fit.py`, `rakit.py`)**: kandidat paralel 8 donor (maks. 2 gelombang × 4 worker, `fast_cand=True`), pemeringkatan bebas *gate* (`ranked_nogate`), spesialis *appearance/hairline* (`ranked_style`), spesialis poni/sisi/ekor (`ranked_cap`, `ranked_sides`, `ranked_low`), deteksi poni lurus *French crop* (`is_french_crop`), penyempitan `is_short_quiff` (`q_peaky >= 0.43`) agar rambut belah samping & *two-block* tidak dikira jabrik, preferensi sisi *low-taper* (`dh_mid >= 0.45`), serta guard `has_bangs` di `crown_gap()` agar foto berponi tidak terkompresi tengkoraknya.
  - **Juri Multi-Sinyal & Rakit 2-Mode (`rakit.py`, `fit.py`)**: skor gabungan siluet (`0.56`) + bukaan dahi (`0.26`) + struktur DINOv2 (`0.18`), penjaga lubang botak belakang 3D (`back_gap > 0.14`), bonus mesh 3D volumetrik untuk *dreadlocks*, 2 pola rakit (`mullet` khusus rambut panjang/ekor leher dan `twoblock` untuk potongan pendek/menengah; dilewati otomatis pada `is_dreads`), dan syarat rakit wajib menang jelas `> best + 0.012` atas rambut tunggal.
  - **Polesan Visual**: kubah tengkorak atas merata di `conform_nape_to_base`, pembersihan noda 2D cambang (*sideburn*) & sudut UV puncak kepala botak, anti-visor `+Z` pada poni depan, garis fade belakang lebih turun untuk rambut ikal, serta tombol **🧩 Rakit Manual 2-Bagian…** di Tab 02 + perintah CLI `fit.py rakit` (lengkap terjemahan EN).
  - **Benchmark Hold-Out Buta (8 wajah baru: 6 tunggal + 2 lembar 4 Sisi) vs `v2-ai` lama**: 8/8 lebih cepat (`121,2 d` → `94,0 d`, **+22,4%**), 8/8 `0` tekstur hilang; perbaikan tambahan lolos pada Beckham Putra (`170377` *French crop*), Peralta (`107484` belah samping), `701961` (`157041` 3D dreads), tanpa regresi di Marukawa (`126861`) dan Witan (`103036`). Semua tes lulus (`dev/test_rakit.py` 11/11, `dev/smoke_gui.py` 23/23).
  - **Catatan penyempurnaan lanjutan**: masih ada batas bentuk pada beberapa rambut sangat tipis/kompleks dan kasus ikal sedang vs ketat yang perlu dipoles lagi pada iterasi rambut berikutnya; belum diuji penuh di dalam game / exe rilis.

- **Opsi baru "Bentuk telinga dari foto depan" (Tab 01, awalnya mati; `ears.py`, `models/ear_shape.npz`)**:
  - Permintaan pengguna: bentuk telinga semirip mungkin dengan foto. MediaPipe tidak punya titik telinga, jadi selama ini bentuknya selalu ikut base. Slider dan engsel hanya menggeser atau membukanya.
  - Model bentuk: 9.883 base template punya titik telinga yang sama, dengan ±9.300 bentuk yang benar-benar berbeda. `dev/make_ear_shape.py` merapatkan cincin pangkalnya, membuang bagian yang sudah ditentukan oleh cincin itu, lalu menyimpan 40 arah variasi per sisi. Pangkal dan kulit di sekitarnya tidak ikut bergerak. Dilatih dengan separuh library, 40 arah itu menyisakan 0,78 mm per titik di separuh lainnya (dari 2,92).
  - Pembacaan garis: segmenter memberi posisi kasar kulit, rambut dan latar, lalu GrabCut mencari tepinya sampai piksel (angka acaknya dikunci, jadi foto yang sama memberi hasil sama). Garis berhenti di rambut dan di lekuk antara cuping dan pipi.
  - Pencocokan (`ears.Fitter`): dicari telinga alami paling mungkin yang garis luarnya sama dengan foto. Kedua telinga boleh bergeser bersama (1,5 mm ke samping, 6 mm ke atas/bawah, 1 sd). Sudut kepala yang salah baca dan letak telinga yang berbeda tidak bisa dibedakan dari satu foto depan, jadi **bentuknya ikut foto, tetapi letaknya tetap dari base**.
  - Base tetap dipakai bila salah satu syarat ini gagal: kepala menoleh > 5°; garis salah satu telinga < 35 mm atau tidak ditemukan; tidak ada ujung atas atau cuping yang terlihat; garis hasil meleset > 2 mm (rata-rata) atau > 3 mm (95%); geser bersama > 3 / 15 mm; atau bentuknya lebih tidak biasa dari 99% telinga library. Alasannya dicetak di log (`ear shape: ...`).
  - Uji simulasi (telinga library yang tidak dipakai melatih model, dipasang di kepala lain; sudut kamera meleset ±0,7° / ±1,5°), kriteria ditulis lebih dulu dan diperketat sebelum uji akhir. 199 pasangan, 396 telinga, **lolos**:
    - garis luar 2,95 → 0,42 mm (cara sekarang, geser/buka saja: 2,03);
    - seluruh bentuk 3D 38% lebih dekat, dan membaik di 98% telinga;
    - telinga rata-rata library **tanpa foto** sudah 29% lebih dekat. Dibanding itu, tambahan dari foto 13% (unggul di 82% telinga). Jadi foto terutama memperbaiki garis luar, sedangkan lekukan dalam hanya sedikit;
    - segitiga yang terbalik terhadap base 68 (telinga aslinya 465).
  - Uji 51 foto yang tidak dipakai menyetel (tetapi pernah dipakai menguji versi 1 dan 2): 26 foto desain untuk memperbaiki syarat, lalu 25 foto final sekali jalan dengan cara yang dikunci. Di foto final, 16 dipakai dan 9 dilewati, termasuk Cisse yang dulu salah baca. Semua garisnya lebih dekat ke foto, tidak ada celah, dan semua bentuk 3D terlihat wajar. **Satu kriteria gagal**: anting emas Julian (telinga kanan) terbaca sebagai cuping, ±4 mm terlalu rendah. Karena itu opsinya **awalnya mati**. Run akhir pertama berhenti karena salinan gambar sementara bersifat read-only; yang diubah hanya salinan itu.
  - Kode terpasang dibandingkan dengan versi uji yang dikunci di 51 foto: keputusannya sama. Dengan angka acak GrabCut yang sama, bentuknya sama persis di wajah-wajah yang ditelusuri (0,0 mm) kecuali di Julian (0,9 mm). Versi uji menghitung titik kembar pada base dua kali, dan kode terpasang menghitungnya sekali. Pengaruh angka acak (bibit 0–4): median 0,2 mm, terbesar 2,8 mm (anting Gabriel) dan 1,0 mm (Camarda, foto buram). Dua foto desain (227081, Marcos) bisa berubah antara dipakai dan dilewati.
  - Rumakiek dan Witan, generate penuh dengan opsi mati dan hidup: hanya telinga yang berubah (sampai 8,2 mm). Kulit lain 0,0000 mm, mesh lain termasuk rambut sama, dan titik kembar tidak terpisah. Tekstur Rumakiek sama persis; di Witan ±0,03% piksel berubah tipis. Tambahan waktu 0–2 detik. Normal tersimpan tetap sesuai bentuk (median 4°).
  - Garis luar saat kedua versi digeser ke posisi terbaiknya (kiri / kanan): Rumakiek 1,5 / 1,6 → 0,4 / 0,35 mm, Witan 0,8 / 0,8 → 0,3 / 0,3 mm (pembanding: `Telinga 3`). Bila posisi ikut dihitung: Rumakiek 1,7 / 1,5 → 1,6 / **2,2** mm, Witan 1,4 / 1,3 → 1,4 / 1,1 mm. Jadi bentuknya membaik, tetapi posisinya tidak selalu.
  - Slider telinga bekerja di atas bentuk baru (`ear_fit` di cache; engsel dan batas bukaan dihitung ulang), dan rambut serta kepala tetap dibangun tanpa perubahan telinga (`shape.without_ears`). Preview 3D ikut berubah. Opsi ini juga terbawa ke batch. Berlaku setelah generate ulang penuh, bukan lewat tukar rambut.
  - Batasan: hanya foto depan dan base template; lekukan dalam hanya perkiraan; tekstur telinga tetap dari base (noda telinga kanan Witan masih ada). Anting besar bisa dibaca sebagai cuping, atau memotong garis cuping (Gabriel).
  - Tanpa centang tidak ada yang berubah: 13 berkas Witan dari state lama sama persis dengan commit sebelumnya. Tes baru `dev/test_ear_shape.py`, `dev/test_ears.py` disesuaikan, smoke test GUI 22/22. Belum diuji di game dan di exe rilis.
- **Melebarkan telinga kini membukanya seperti engsel, lekukannya tidak berubah (`shape.open_ear`, `fit.move_ears`)**:
  - Laporan pengguna (Rumakiek): lekukan dalam telinga jadi aneh. Entri di bawah menggeser telinga lurus ke luar, jadi semua regangan jatuh di ±1 cm kulit antara pipi dan lekukan, yang berubah menjadi dinding datar. Di Rumakiek (+7,6 mm), 37% sisi yang terlihat meregang > 20%, terbesar 223%. Ukuran lama merata-ratakan seluruh telinga, sehingga cacat ini tidak terlihat.
  - Sekarang tiap telinga berputar pada garis pangkal depannya (7 titik engsel per telinga). Bobotnya naik dalam 20 mm di sepanjang kulit dari pangkal atas, belakang dan bawah, jadi kulit yang meregang ada di balik telinga. Titik terluar bergeser persis sebesar yang diminta.
  - Batas bukaan per telinga (`ear_most`) dihitung saat fit: paling jauh 10 mm (batas slider), paling besar **55°** dari kepala (`EAR_OPEN`), dan berhenti sebelum ada segitiga yang terbalik. Telinga base normalnya 13–43° (median 29°, 120 telinga). Angka 55° dipilih dengan mata di dua telinga: mulai 65–70° punggung telinga terlihat dari samping. Rumakiek sekarang 46° dan Witan 38°.
  - Normal dan tangen ikut berputar (`fit._turns`; `fmdl.py` kini membaca tangen). Game memakai normal dari berkas: tanpa ini normalnya meleset 18° (median) di telinga Rumakiek yang dibuka, sekarang 3°, sama seperti aslinya.
  - Rapat, ukuran, tinggi dan cuping tetap seperti entri di bawah. Engsel juga dicoba untuk merapatkan, tetapi pada −8 mm ada segitiga terbalik di 16–57 base (cara sekarang: 4).
  - Uji akhir: 60 base baru (seed 5), kriteria ditulis lebih dulu, **semua lolos**: titik di luar telinga 0,000 mm; 0 segitiga terbalik pada +3, 5, 8 dan 10 mm; regangan sisi yang terlihat pada +8 mm 23,3% → 6,7% (lebih kecil di 60 dari 60 base); gerakan lain sama dengan versi sebelumnya; ujung telinga meleset 0,0000 mm; sudut akhir paling besar 55,0°. Gambar 8 base pertama terlihat wajar. Uji sebelumnya (seed 4) **gagal** sebelum ada batas sudut: ujung meleset sampai 2,4 mm dan satu telinga terbuka ±90°. Perbaikan normal dibuat setelah uji seed 5 dan tidak mengubah posisi titik.
  - Batasan: 98% / 82% / 53% telinga bisa dibuka penuh 5 / 8 / 10 mm, sisanya berhenti lebih dulu (terkecil 3,6 mm). Dari samping, telinga yang dibuka terlihat sedikit lebih sempit. Tekstur base di punggung telinga kasar, dan garis-garisnya lebih terlihat dari belakang karena telinganya terbuka.
  - Rumakiek dan Witan dibangun ulang: rambut tetap 111730 dan 37531. Kulit di luar telinga, kulit kepala, rambut dan semua tekstur sama persis. Wajah yang telinganya tidak digeser juga sama: 13 berkas Witan dari state lama identik dengan hasil kode sebelumnya.
  - Wajah yang di-generate dengan kode entri di bawah tidak punya data engsel, jadi memakai cara kotak lama sampai di-generate ulang penuh. Tes `dev/test_ears.py` diperbarui; smoke test GUI 22/22. Belum diuji di game dan di exe rilis.
- **Menggeser telinga kini hanya menggeser daun telinga (`shape.ear_points`, `fit.move_ears`)**:
  - Laporan pengguna (Rumakiek): saat telinga dilebarkan, mesh kiri dan kanan kepala di area rambut ikut melebar. Penyebabnya dua:
    - area telinga lama (`shape.ear_weight`) berupa kotak. Di 60 base acak, median 49 titik di luar telinga mendapat bobot (terbesar per base: median 0,83), sedangkan 102 titik telinga berbobot < 0,5, termasuk cuping;
    - rambut donor ditempelkan ke titik wajah, termasuk telinga, lalu dibentuk dengan membaca wajah jadi. Walaupun kulit kepala sudah diam, kartu rambut 44–165 mm dari telinga masih berubah sampai 5 mm.
  - Base template Konami (10.040 dari 13.045 di library, termasuk semua yang dipilih otomatis untuk wajah berambut) punya titik UV yang sama. Jadi titik telinga ditentukan sekali di bentuk rata-rata 40 base dan disimpan di `models/ear_weight.npy` (188 titik per telinga, dibuat oleh `dev/make_ear_weight.py`). Garis potong segitiganya berbeda antarbase, sehingga yang dipakai adalah titiknya.
  - Semua geseran telinga (slider melebar, ukuran, tinggi, cuping, dan `ear_shift`) hanya menggerakkan titik itu. Wajah, rambut dan jenggot dibangun dengan telinga belum digeser. Telinga baru digeser setelah rambut dibentuk, sebelum langkah merapikan helai di depan telinga.
  - Bobot untuk rapat, ukuran, tinggi dan cuping naik sesuai tonjolan dari bidang pangkal (penuh di 15 mm), supaya kulit tidak terlipat. **Koreksi**: di versi ini, melebarkan masih berupa geseran lurus. Klaim bahwa bentuk telinganya lebih terjaga ternyata salah (lekukannya cacat), dan caranya sudah diganti engsel di entri di atas. Angka 11 dari 60 base dan 60% yang dulu ada di sini milik cara lurus itu, jadi sudah dihapus.
  - Uji akhir: 60 base yang tidak dipakai membuat bobot maupun memilih cara, dengan kriteria ditulis lebih dulu. Semua lolos: titik di luar telinga 0,000 mm (cara lama pada +10 mm: median 45 titik bergeser, sampai 10 mm), 0 segitiga terbalik saat melebarkan sampai +10 mm, dan di 16 uji slider jumlah base dengan segitiga terbalik tidak lebih banyak dari cara lama. Rapat −10 mm: 60 → 18 base. Ukuran −10 mm: 35 → 32 base, tetapi jumlah segitiganya 439 → 585.
  - Rumakiek dan Witan, tanpa dan dengan geseran: yang berubah hanya daun telinga. Kulit lain, kulit kepala, rambut (4.118 / 1.942 titik), mata dan semua tekstur sama persis.
  - Preview 3D memakai titik yang sama. Wajah yang telinganya tidak digeser tetap sama: Witan dari state lama, 13 berkasnya sama persis dengan hasil kode sebelumnya.
  - Base non-template dan hasil build lama tetap memakai cara lama. Proyek yang memakai slider telinga akan berbeda setelah di-generate ulang, karena sisi kepalanya tidak ikut bergeser lagi.
  - Tes baru `dev/test_ears.py`; smoke test GUI 22/22. Belum diuji di game dan di exe rilis. Koreksi telinga otomatis dari foto tetap **tidak** dipasang.
- **AI Hybrid 3D: ikal longgar terbaca, dan Kualitas tinggi tidak lagi menukarnya dengan rambut lurus (`hairsculpt.curl_ratio`)**:
  - Borsani (ikal di depan dan atas) dan 2e0b4680 (keriting sedang, poni Kualitas tinggi lurus) terbaca hampir tidak ikal (`p_curly` 0,06 / 0,38). Label ikal di bank juga 0 untuk semua donor teratasnya, termasuk 126867 yang di render ikal.
  - Ukuran baru dari gambar: rata-rata kerapian serat di atas alis pada jendela 8 px dibagi 3 px (ikal longgar berbelok dalam beberapa mm). Ambang 0,81 dan bobot potongan 1,0 dipilih setelah melihat hasil di foto yang sama.
  - Dari 41 foto itu, 4 dari 10 foto keriting ada di bawah ambang (Pablo 0,63, Walisson 0,70, Borsani 0,78, 2e0b4680 0,78); foto lurus mulai 0,84 (Luiz). Pemisahannya rapuh: dengan tepi rambut dibuang 10 px, Luiz (lurus) terbaca 0,75.
  - Betinho (0,92) tidak tertangkap pembaca ini maupun yang lama. Ikal rapat pendek terbaca sekitar 1.
  - 8 foto yang tidak dipakai menyetel (penilaian mata tidak buta): Lontani (ikal longgar) terbaca 0,72, dan 7 foto lurus tidak terbaca ikal.
  - Pilihan AI: bila terbaca ikal longgar, `p_curly` dinaikkan ke ≥ 0,8, sehingga donor keriting naik peringkat. Flag gaya (`is_curly` dll.) tidak berubah.
  - Kualitas tinggi: untuk foto ikal longgar, skor kandidat dan rakitan dikurangi selisih ikal render − foto (render yang lebih lurus kalah).
  - Hasil: 2e0b4680 → 148586 (ikal di depan dan atas; sebelumnya rakitan berponi lurus 115657); Borsani → 132398 (atas ikal; sebelumnya 113409 lurus).
  - Pablo (foto ikal, 0,61) berubah dari 154077 ke 46237, pilihan pertama AI, juga keriting dengan ikal lebih tegas.
  - Hanif, hansamu dan Betinho: rasio di atas 0,81, jadi seharusnya tidak berubah (tidak di-generate ulang).
  - Tes di `dev/test_sweep.py`.
- **AI Hybrid 3D: arah sisiran rambut ikut foto (`hairsculpt.sweep`, `fit.finish_hair`)**:
  - MV: di foto rambut disisir ke kiri, tetapi hasil AI biasa (143428) maupun Kualitas tinggi (rakitan dari 173264) ke kanan. Tidak ada yang dicerminkan; donornya memang disisir ke arah sana, dan pilihan cermin AI hanya sedikit menimbang arah serat.
  - Kini setelah rambut dibangun, arah sisiran foto dan render depan dibaca: rata-rata sin 2θ serat (structure tensor, kepala kanonik 512 px, rambut di atas alis, di antara pipi), berbobot koherensi.
  - Bila keduanya ≥ 0,15 dan berlawanan, rambut yang sama dibangun sekali lagi dalam versi cermin ("hair combed the other way than the photo … mirrored, built again"). Berlaku juga untuk tiap kandidat Kualitas tinggi dan untuk donor pilihan manual.
  - Batas pengujian: 34 pasangan foto/hasil, tetapi hanya 7 yang arahnya jelas (label Claude, bukan pengguna; foto Bonomi sebenarnya tidak terbaca, +0,002). Skala 512 px dipilih setelah 256 px gagal di MV, dan ambang 0,15 dipilih supaya hanya kedua MV yang lewat. Jadi kecocokannya dihitung di data yang sama dengan yang dipakai menyetel.
  - Dicek ulang tanpa tepi rambut (erosi 10 px): tanda arah pasangan berlabel yang terbaca tetap dan bacaannya lebih kuat (MV −0,42 vs +0,42 / +0,67). Syahrul jelas berlawanan (−0,36 vs +0,37), tetapi tidak lewat ambang (foto −0,144).
  - Di foto yang tidak dipakai menyetel, sisiran samping yang jelas tidak terbaca (Zaccagno +0,02, Zanaga −0,05). Salah balik belum diuji di foto lain.
  - MV kini: AI biasa −0,29, Kualitas tinggi −0,16, searah foto (−0,21).
  - Hanif, hansamu dan Betinho: arah fotonya di bawah ambang, jadi seharusnya tidak berubah (tidak di-generate ulang).
  - Tes baru `dev/test_sweep.py`.
- **Kualitas tinggi melewati donor kembar (`rakit.hair_key`)**:
  - Library punya rambut yang sama di bawah ID lain: model rambut (titik, UV, segitiga, material, nama tekstur) dan tekstur rambutnya identik, hanya ID di folder tekstur yang beda. Contoh: mullet 1741 / 134848 / 139987 dibangun tiga kali dengan skor persis sama.
  - Kini kandidat yang sidik rambutnya sama dengan pick pertama atau kandidat sebelumnya dilewati ("skipped (same hair as …)"). Satu sidik ±0,01 detik.
  - Mullet 250193220: 7 → 5 build, hasil sama (1750, 0,666).
  - Library: 61 kembar dalam 52 kelompok dari 12.176 donor, jadi penghematannya hanya sesekali. Pool Hanif tidak punya kembar, jadi hasilnya tidak berubah.
- **Rakit tidak lagi batal karena tekstur base yang hilang (`rakit.merge`)**:
  - Base 174692 di library merujuk `eye_srm.dds` yang tidak ada di foldernya, jadi pemeriksaan tekstur menolak rakitan untuk foto 302214028, padahal wajah satu-donor membawa celah yang sama.
  - Kini hanya tekstur yang rusak *karena* rakitan yang dihitung (dibandingkan dengan wajah pertama). Hasil foto 302214028: rakitan 109237 + 111428 (0,786 lawan 0,784), lalu volume dibentuk (0,856).
- **Kualitas tinggi lebih cepat: Hanif 171 → ±105–115 detik, hasil sama (`rakit.build_candidates`, `hairsculpt.pick_for`)**:
  - Waktu terbanyak ada di 8 kandidat rambut tambahan yang dibangun satu per satu (124 detik), dan tiap build membaca ulang foto untuk memilih topologi (3 detik × 9).
  - Kini kandidat dibangun berdampingan di maksimal 4 proses (`ProcessPoolExecutor`, spawn; benang dibagi per proses; bila batch menjalankan 2 worker, jatah CPU dari `OKARIN_WORKER_THREADS`). Pick tiap kandidat diambil dari pick pertama (`'cand'` di hasil `pick_best_topology`), dan skor dihitung begitu satu build selesai.
  - Pilihan dan urutan donor rakitan tetap urutan peringkat. Build dengan pick turunan identik byte-per-byte dengan cara lama (1674: face.fpk dan tekstur). Hanif tetap rakitan 164830 + 837 (0,730).
  - Bila pool gagal jalan atau satu build gagal, kandidat itu dibangun satu per satu seperti sebelumnya.
  - Puncak memori ±3,2 GB untuk worker + 4 proses. Label opsi kini "+±2 menit".
  - Diuji lewat `worker_daemon.py` (dev). Exe rilis belum diuji, tetapi `facebuilder.py` sudah memanggil `freeze_support`.
- **Rambut panjang terurai tidak lagi terbaca "ditarik ke belakang" (`hairsculpt.pick_best_topology`)**:
  - Hanif (4cb434e7), berlabel lurus panjang terurai belah tengah, terbaca ditarik ke belakang, sehingga rambut panjang tidak dipertimbangkan dan hasilnya berponi menyamping. Salah satu bukti "ditarik" justru rambut di samping leher, padahal itu juga ciri rambut panjang terurai.
  - Kini "ditarik" juga mensyaratkan tidak ada rambut menjuntai di samping leher dari depan (`neck_q` < 0,06): yang diikat 635336 0,008 dan 62be44da 0,026; Hanif 0,104.
  - 39 foto berlabel: salah baca gaya 11 → 10 (Hanif benar; tidak ada salah baca baru).
  - Hanif Kualitas tinggi: rakitan 164830 + 837 (0,730), rambut panjang belah tengah jatuh di kedua sisi, tanpa poni menyamping.
- **Dicoba lalu dibatalkan: tinggi jambul dari foto samping (Julian)**:
  - Foto samping membaca puncak rambut 29 mm di atas render, sedangkan foto depan cocok.
  - Menskalakan tebal rambut atas (×1,6) maupun menarik ujung rambut ubun-ubun ke atas (+29 mm) sama-sama menurunkan skor gabungan (0,695 → 0,686 / 0,665), sehingga otomatis dibatalkan.
  - Kemungkinan posisi vertikal kamera foto samping yang meleset, bukan rambutnya. Langkah ini tidak dipasang.
- Smoke test GUI 22/22.
- **Rambut cokelat pendek tidak lagi terbaca hitam (`hairmatch.photo_features`)**:
  - Untuk rambut pendek (area rambut di atas kepala kecil), warna diambil dari 15% piksel tergelap, lalu untuk pola buzz digelapkan lagi (L × 0,56, warna dinetralkan). Rumus itu dibuat untuk stubble di atas kulit kepala (nicola), tapi ikut kena pada rambut pendek padat:
    - Camarda: L median 58 dengan kroma 12 (cokelat tua) terbaca L 11, lalu cabang "hitam pekat" mengecatnya hitam;
    - Luiz: 29 → 4; Julian: 19 → 1.
  - Kini cara tergelap hanya dipakai bila rambutnya campuran stubble dan kulit, yaitu 15% tergelapnya pun terang (> L 45; nicola 67). Rambut pendek padat memakai median.
  - Hasil: Camarda 58 cokelat, Luiz 29, Julian 19 / Dedik 16 / Dwiki 24 (tetap hitam), nicola 32 (tidak berubah).
  - Render Mode 2: Camarda cokelat (L 48 vs foto 58); Luiz cokelat sangat gelap (L 17 vs 29).
- **Uji Pablo (4 Sisi, Kualitas tinggi)**: foto samping membaca fade low (8 mm di atas telinga, −20 mm di belakang), terpilih 154077, ekor ×1,32 dari foto belakang (rambut berakhir 27 mm lebih rendah); siluet 0,762 → 0,771. Smoke test GUI 22/22.
- **Kulit kepala botak tanpa bintik (`fit.photo_hair_on_top`, `fit.clean_bald_scalp`)**:
  - Laporan pengguna (Boaz, ID 31753, Donor Library): kepala botak licin di foto, tapi di hasil kulit kepalanya berbintik.
    - Donor rambut terpilih 59560 adalah kepala buzz cut dengan cat stubble halus di kulit kepala, tanpa kartu rambut.
    - Transplantasi rambut memindahkan cat itu dan mewarnainya ke kulit gelap Boaz, tapi bintiknya tetap, di tekstur maupun di normal map.
  - Bila foto botak, setelah transplantasi butiran halus di kulit kepala dan belakang kepala dihaluskan, di warna maupun normal map. Warna dan gradasi besar tetap; alis, telinga, wajah dan jenggot tidak disentuh. Blur dibungkus di garis u 0/1.
  - Ukuran "botak" = porsi rambut vs kulit di atas dahi pada foto depan: Boaz dan botak.webp 0,000; nicola (hampir botak, stubble) 0,68; Matheus (fade pendek) 0,65. Ambang 0,05.
  - Boaz: butiran kulit kepala 3,18 → 0,45. Smoke test GUI 22/22.
  - Uji GUI berikutnya (AI Hybrid 3D, donor 111928): bintik masih ada, ditambah "potongan" di dahi. Langkah ini awalnya hanya di jalur Donor Library.
    - Kini juga berjalan di AI Hybrid 3D, setelah langkah kulit kepala Mode 2, pada tekstur dan normal map di file.
    - Blur diperkuat (1/80 tekstur): bintik dan tambalan kecil hilang.
    - Area mulai 3 cm di atas alis dengan peralihan lebar, sehingga batas foto-dahi melebur.
    - Boaz Mode 2: butiran 2,11 → 0,44.
    - Catatan: foto Boaz terbaca buzz, bukan botak, di pemilih Mode 2 (kelas botaknya tidak terpicu).
  - Uji GUI ketiga: bercak hilang, tapi kulit kepala jadi polos tanpa tekstur, dan batas dengan dahi berpori terlihat jelas. Diganti:
    - **Kulit kepala yang dicat foto dilindungi**: bobot cat foto dari `texproj.project`; kubah kepala yang terlihat di foto adalah kulit asli pemain.
    - **Di sisanya**: warna dasar halus (blur 1/80) ditambah detail pori dari dahi foto sendiri (petak 1–3,5 cm di atas alis, tengah), yang diulang dengan pencerminan.
    - Hanya skala pori (< ±2,5 piksel di 1024) dengan amplitudo dibatasi ±8. Versi pertama ikut mengulang kerut dahi menjadi garis-garis di belakang kepala.
    - Berlaku untuk warna dan normal map. Boaz (Donor Library dan AI Hybrid 3D): bercak hilang, pori halus menyambung, tanpa batas di dahi.
    - **Dikonfirmasi bagus oleh pengguna** (2026-11-30).
- **Garis di belakang telinga sampai leher (normal kulit di sambungan mesh) dilas (`fit.weld_skin_normals`, `portrait.skin_seams` / `welded`, `viewport.py`)**:
  - Laporan pengguna (Julian 4 Sisi, sama seperti Boaz sebelumnya): ada garis di belakang kepala, dari belakang telinga turun ke leher, yang juga terlihat di game.
    - Bagian belakang kepala dan leher ada di potongan kulit `hair_high`, bukan di `face_high`. Tekstur di sambungan identik (UV sama), tapi normal tersimpan kedua mesh di titik sambungan berbeda: median 6,7°, sampai 21,3° (donor Konami aslinya 1,7°, maks 8,3°).
    - Setelah kepala dibentuk ke foto dan tengkuk disesuaikan, normal tiap mesh diatur sendiri-sendiri, sehingga cahaya patah tepat di sambungan.
  - **File game**: di akhir build (setelah `sculpt_head`), titik berimpit (< 0,5 mm) antar-mesh kulit `fox_skin_mat` di `face_high` dan `hair_high` diberi rata-rata normal satuannya. Julian: 221 titik, selisih 21,3° → 0,00°. Berlaku untuk semua mode.
  - **Preview**: renderer aplikasi (`portrait.render`, dipakai Tab 05, miniface, dan penilaian rambut) dan viewport Tab 03 menghitung normal per mesh dari geometri, jadi garis itu juga tampak di sana. Keduanya kini menyamakan normal di titik sambungan kulit.
  - Smoke test GUI 22/22.
  - Uji GUI pengguna: garis di samping hilang, tapi di belakang atas kepala masih ada lipatan melengkung (tidak membulat).
    - Penyebabnya: potongan kulit belakang dibelah di garis tengah belakang untuk UV (u 0/1). Titik kembar di mesh yang sama juga punya normal berbeda, sedangkan pengelasan awal hanya antar-mesh.
    - Kini titik berimpit di dalam satu mesh ikut dilas, di file game maupun di preview. Julian: 328 titik; lipatan hilang.
    - Lipatan hingga 102° di pangkal daun telinga (tertutup telinga) dibiarkan: menghaluskannya menggeser titik sampai 15 mm.
- **Kualitas tinggi: tingkat fade dibaca dari foto samping (`rakit.fade_from_sides`, `fit.finish_hair_best`)**:
  - Foto depan membaca skin fade tinggi Julian (4 Sisi) sebagai "low". Pembacaan fade Gemini dari foto samping hanya aktif bersama pahat Multi-Sudut, yang merusak siluet depan.
  - Lewat kamera tiap foto samping, rambut padat dicari pada tiap ketinggian di dua pita kedalaman: di atas telinga (bagian bawahnya tertutup daun telinga) dan di belakang telinga. Pita di depan telinga tidak dipakai, karena garis rambut pelipis memang tinggi pada semua orang.
    - Belakang telinga ≤ −25 mm: tidak ada fade, bacaan foto depan dipakai.
    - Di atas telinga ≥ 50 mm: high.
    - Selain itu: mid bila belakang ≥ 0, low bila di bawahnya.
    - Hasil: Betinho tetap (−40 mm), Matheus low (atas 40, belakang −6), Julian high (atas 58, belakang 8).
  - Berlaku hanya di Kualitas tinggi, dengan foto samping dan fade "Otomatis". Gaya panjang, ditarik ke belakang, gimbal dan buzz dikecualikan. Rambut pilihan pertama dibangun ulang dengan fade itu, dan semua kandidat memakainya.
  - Julian ujung-ke-ujung:
    - siluet depan kandidat naik (contoh 161181: 0,751 → 0,789);
    - terpilih 161181, skor gabungan 0,701 (sebelumnya 0,688); samping lebih bersih dan potongan lebih rapi dari depan.
    - Masih kurang: atas rambut di foto lebih tinggi, dan sisa cat rambut di samping.
  - Smoke test GUI 22/22.
- **Rakit: jenggot 3D selalu dari wajah dasar (`rakit._beard_triangles`, `rakit.merge`)**:
  - Uji GUI Julian (4 Sisi, ID 30899): jenggot 3D wajah dasar terbuang karena berada di wilayah "samping", lalu salinan jenggot dari donor samping yang dipakai, dengan material plain dan warna disamakan ke rambut.
  - Kini mesh bertekstur jenggot (jenggot 3D yang ditanam, `beard_*`) dari wajah dasar disimpan utuh dan tidak diubah materialnya; dari donor lain dibuang.
  - `hair.beard_faces` (berdasar jarak ke kulit) tidak dipakai, karena juga menangkap rambut samping pendek donor fade (147442 terbuang seluruh sampingnya).
  - hansamu tidak berubah.
- **Catatan uji 4 Sisi di GUI**:
  - Betinho cocok dari 4 sudut (165035).
  - Julian: fade samping yang tinggi (hampir botak) belum tertiru. Semua kandidat hanya 0,55–0,63 di siluet samping, dan fade terbaca "low" dari foto depan.
  - Opsi Multi-Sudut v2 (`hair_multi_view`) dicoba: siluet samping naik (0,64–0,71) tapi siluet depan turun jauh (0,49–0,66), dan skor gabungan lebih rendah. Opsi itu tetap bawaan mati.
- **Tahap 5a rencana rambut: foto samping/belakang ikut menilai dan membentuk rambut di Kualitas tinggi (`rakit.render_from`, `rakit.view_scores`, `fit.finish_hair_best`, `rakit.shape_to_photo`)**:
  - Foto multi-sudut dari Tab 01 (lembar 2×2 "4 Sisi" dipecah otomatis oleh `fit.py prep`) sudah punya kamera hasil `fit.solve` (matriks afin 2×4 per foto).
  - `rakit.render_from` merender wajah lewat kamera itu, sehingga render sejajar per piksel dengan foto samping/belakang. `view_scores` = IoU rambut foto vs render untuk tiap foto.
  - **Pemilihan**: bila ada foto samping/belakang, skor tiap kandidat (dan rakitan) = 50% siluet depan + 50% rata-rata siluet samping/belakang. Tanpa foto tambahan, perilakunya tidak berubah.
    - Matheus: pemenang siluet depan 144737 (0,720) menumbuhkan rambut rendah di samping yang di foto ber-fade (samping 0,61).
    - Hasil Matheus: rakitan 132153 (atas) + 128685 (samping/belakang), skor 0,750.
    - Betinho: 165035 (depan 0,883, samping/belakang 0,693), sama dengan pilihan manual pengguna dulu.
  - **Bentuk**: tiap langkah diterima memakai skor gabungan yang sama. Ekor/tengkuk diukur dari foto belakang bila ada: batas bawah rambut di tengah tengkuk, foto vs render, dalam milimeter lewat skala kamera.
  - Uji: Matheus & Betinho (lembar 4 Sisi), dicek dari depan, kanan, kiri, belakang. Smoke test GUI 22/22; `dev/test_rakit.py` lulus.
  - Risiko tercatat:
    - foto depan 4 Sisi Betinho terbaca lurus (p_curly 0,0), sehingga potong poni rata ikut aktif pada poni keriting; tampilannya tidak rusak;
    - tambahan waktu ±1 menit (3 render per kandidat).
- **Rakit: ujung kartu yang terpotong ditekuk ke kulit kepala; syarat rakit diperketat (`rakit.tuck_cut_ends`, `fit.finish_hair_best`)**:
  - Uji GUI pengguna: Castiello dan hansamu bagus, Hanif Sjahbandi (ID 30920, foto 4cb434e7) jelek, dengan baji hitam tajam di pelipis.
    - Rakitannya: atas 143661 (disisir ke belakang) + samping/belakang 16858 (rambut panjang).
    - Helai panjang 16858 berakar di ubun-ubun dan dipotong di garis atas. Rambut dasar yang menempel rapat tidak menutupi tepi potongan, sehingga tepi itu berdiri dari kepala.
  - **Tekuk ujung potongan**: pada kartu yang terpotong, titik di dekat garis potong diturunkan ke titik tengkorak terdekat (90% di garis potong, memudar sepanjang 2 cm), sehingga ujungnya masuk ke bawah rambut di sebelahnya. hansamu tetap setara versi yang lolos game (siluet rakitan naik 0,524 → 0,544).
  - Di Hanif sisa bajinya masih terlihat, karena bagian tengah helai samping 16858 di pelipis tidak cocok dengan atas yang disisir ke belakang. Karena itu:
    - rakitan kini hanya dipakai bila siluetnya **tidak lebih buruk** dari rambut tunggal terbaik (sebelumnya toleransi 0,005; Hanif 0,652 vs 0,654);
    - **foto yang terbaca rambut ditarik ke belakang tidak dirakit**, karena alirannya menerus dari dahi ke belakang dan potongan di tengah alur selalu terlihat.
  - Hasil lewat `fit.py`: Hanif memakai 16858 tunggal + bentuk (volume ×1,2), tanpa baji; hansamu tetap dirakit. `dev/test_rakit.py` + tes tekuk; smoke test GUI 22/22.
- **Jenggot ganda di AI Hybrid 3D: head shell donor yang menutupi wajah dibuang (`fit.drop_face_shell`)**:
  - Laporan pengguna (uji GUI hansamu): jenggot tampak dua lapis dari samping. Penyebabnya bukan rakit, karena build itu memakai rambut AI biasa (Kualitas tinggi mati, donor 68354).
    - Head shell donor 68354 menutupi seluruh kepala, termasuk dagu. Di area wajah, shell masih berbentuk wajah donor: rata-rata 5 mm dari wajah kita, sampai 57 mm.
    - Shell menggambar alpha tekstur wajah (termasuk bulu jenggot yang sengaja disisakan untuknya), sehingga jenggot tergambar kedua kali di permukaan yang bergeser.
    - Geometri dan tekstur wajah build GUI identik dengan build lain; tanpa shell, jenggot tunggal.
  - Segitiga shell di area wajah (di bawah titik telinga, di depannya) kini dibuang; bagian kulit kepala tetap.
  - Mencoba menempelkan shell 1,2–4 mm di atas kulit memberi jenggot tebal seperti stiker dengan tepi kasar, jadi tidak dipakai.
  - Uji: hansamu (68354) 721 segitiga dibuang, dagu bersih dari 4 sudut. Smoke test GUI 22/22.
- **Rakit + bentuk dipasang ke aplikasi: opsi "Kualitas tinggi" (Tab 02 & Batch, AI Hybrid 3D, AI pilih otomatis) (`fit.py`, `rakit.py`, `gui.py`, `batch.py`, `lang.py`)**:
  - `fit.finish_hair_best`:
    - selain 6 kandidat teratas, kini juga membangun 2 spesialis poni (`ranked_cap`) dan 1 spesialis ekor (`ranked_low`);
    - mencoba rambut rakitan (`rakit.assemble` + rapikan telinga), yang dipakai bila siluetnya tidak lebih buruk dari rambut tunggal terbaik (toleransi 0,005);
    - rambut terpilih lalu dibentuk ke foto (`rakit.shape_to_photo`).
  - Gambar mentah helai (`hairraw_<id>_rakit*_*.png`) ikut ditulis, agar pratinjau warna live dan editor Tab 04 juga mengenali kartu donor kedua dan ketiga.
  - API `rakit` kini memakai folder wajah dan state di memori (tidak lagi membaca pkl), karena folder kerja aplikasi juga berisi folder sementara kandidat.
  - Teks opsi: "Kualitas tinggi: bandingkan rambut teratas, rakit & bentuk ke foto (+±3 menit)".
  - Uji ujung-ke-ujung lewat `fit.py`:
    - **hansamu**: 3 menit 55 detik. Rakitan 1733 + 171613 + 4614 dipilih (siluet 0,524 vs tunggal 0,519) lalu dibentuk. `face.fpk` identik dengan versi yang lolos game.
    - **Luiz**: 114721 (bebas motif cornrow); volume dibatalkan karena siluet turun.
    - Smoke test GUI 22/22.
  - Versi pertama hanya mengambil 1 spesialis poni (68001, keriting tapi tidak berlabel keriting) dan meminta rakitan unggul +0,02, sehingga hansamu jatuh ke rambut tunggal dengan poni terbelah.
- **Tahap 4 rencana rambut: modifikasi kartu ke foto, setiap langkah dicek lewat render (`rakit.shape_to_photo`, `dev/test_rakit.py`)**:
  - Dari prototipe yang lolos game (hansamu v2) ke aplikasi; berlaku untuk rambut hasil rakit maupun satu donor. Foto dan render diukur di satu ruang, yaitu bingkai kanonik hairmatch (sejajar mata, ×4).
    - **Potong poni rata**: gerbang `bangs_line` (tepi poni < 0,40 jarak mata di atas alis, tepi rata, helai lurus). Helai depan di bawah garis diangkat ke garis itu, melunak ke pelipis.
    - **Volume**: tinggi rambut di atas tengkorak diskalakan (ubun-ubun dan pelipis, 0,6–1,2). Akar tetap, tidak ada yang di bawah telinga yang bergerak.
    - **Ekor**: dipanjangkan atau dipendekkan (0,75–1,4) ke titik terendah rambut di samping leher di foto; hanya bila foto memang menunjukkan rambut di bawah daun telinga (≥ 1,2 jarak mata di bawah alis).
  - **Render-in-loop**: tiap langkah dirender dan dibandingkan dengan foto.
    - Volume dan ekor hanya dipakai bila siluet naik ≥ 0,002. Perubahan yang tidak terlihat dari depan (misalnya tengkuk rambut pendek yang diperpanjang) tidak diterima begitu saja; versi pertama sempat memanjangkan "ekor" Luiz, Betinho dan Dwiki tanpa bukti.
    - Potong poni boleh menurunkan siluet hingga 0,02: itu keputusan gaya dari gerbangnya sendiri, dan di game potongan inilah yang membuat hansamu mirip (siluetnya turun 0,017).
  - **Uji 7 wajah**:
    - hansamu (rakit): poni dipotong, volume ×0,60, ekor ×0,94; siluet 0,570 → 0,625.
    - Satu donor: Luiz 0,722 → 0,727 (pelipis dirapatkan), Betinho 0,834 → 0,850 (atas lebih tinggi), Dedik 0,884 → 0,893, Oluwasegun 0,726 → 0,748.
    - Dwiki: volume dibatalkan (siluet turun).
  - Ekspor uji game `HASIL/_prototipe_rakit/Hansamu (tahap 4)` dan `Betinho (tahap 4 satu donor)`: **dikonfirmasi tampil di game oleh pengguna**. Hansamu dengan poni rata + mullet; Betinho dengan atas keriting lebih tinggi dan telinga terlihat.
  - Belum dipasang ke Kualitas tinggi / GUI.
- **Tahap 3 rencana rambut: rakit multi-bagian, sambungan dipotong per segitiga, donor dipilih per wilayah (`rakit.py`, `hairsculpt.py`, `dev/test_rakit.py`)**:
  - `rakit.merge(roots, hasil, id, owners)`: 2–3 donor. Wilayahnya: atas (di atas telinga +5,5 cm, ditambah poni), samping, serta belakang & bawah (lebih dari 110° dari wajah, atau 5 cm di bawah titik telinga, tempat ekor yang di foto depan terlihat di samping leher). Donor ke-2 dan ke-3 memakai nama tekstur `rakit2_` dan `rakit3_`.
  - **Sambungan dipotong per segitiga**, bukan per kartu utuh:
    - Kartu Konami berakar tinggi lalu menjuntai, sehingga memilih kartu utuh membuat donor samping/belakang ikut membawa lapisan ke-2 dan ke-3 di ubun-ubun. Pada hansamu ini memunculkan jambul mencuat.
    - Kini setiap donor hanya menyimpan segitiga di wilayahnya, dengan pita tumpang (garis atas turun 2,5 cm untuk donor atas; belakang maju 10° dan naik 2 cm untuk donor belakang).
    - Sel kulit kepala yang jadi bolong diisi kembali dari segitiga yang dibuang (uji: 0 sel bolong).
  - `rakit.assemble(kandidat, foto, id, hasil)`:
    - nilai IoU rambut per zona foto depan (atas, samping, leher) untuk tiap kandidat yang sudah dibangun;
    - donor per wilayah = pemenang zona, hanya bila unggul > 0,03 atas kandidat tunggal terbaik;
    - kalau tidak ada yang unggul, tidak dirakit.
  - `pick_best_topology` kini juga mengembalikan `ranked_cap` (spesialis atas + poni + dahi terbuka) dan `ranked_low` (spesialis ekor di samping leher, hanya bila foto menunjukkannya). Peringkat seluruh kepala bisa melewatkan keduanya; hansamu: 1733 (poni + mullet) tidak masuk 4 besar. Pilihan AI tidak berubah.
  - **Hasil uji 6 pemain Arema (4 kandidat teratas)**:
    - Betinho, Dedik, Dwiki, Luiz, Oluwasegun: kandidat tunggal terbaik sudah menang di semua zona, jadi tidak dirakit.
    - hansamu: dengan spesialis atas 1733, dirakit 3 bagian (1733 atas + 171613 samping + 4614 belakang). Siluet 0,517, setara kandidat tunggal terbaik (0,517–0,519). Tampilan: poni berantakan, samping menutup telinga, ekor mullet.
    - Versi manual v2 (poni rata + volume) tetap lebih mirip; itu pekerjaan tahap 4.
    - Uji game pertama (pengguna): rambut tampil, tapi ada serpihan rambut menembus pipi/rahang. Penyebabnya ujung kartu yang bagian atasnya masuk wilayah donor lain, plus wilayah bawah yang ikut mencakup pipi. Diperbaiki:
      - kartu yang tersisa < 25% (`FRAGMENT`) dibuang utuh, dan tidak dipakai penambal lubang;
      - wilayah bawah hanya di samping/belakang leher (azimut > 75°).
    - Uji game kedua: pipi bersih, tetapi telinga tertutup (di foto terlihat) dan ada helai yang masuk kulit di bawah telinga.
      - `fit.clear_exposed_ears` (rapikan telinga) tidak pernah aktif untuk mullet: gerbangnya meminta rambut < 16% di samping telinga, sedangkan rambut di belakang telinga hansamu terbaca 23–34% (kulit 61–63%).
      - Hasil rakit kini memanggilnya dengan gerbang kulit telinga ≥ 50% (`rakit.tuck_ears`; parameter baru `max_hair` / `min_skin`, bawaan tidak berubah). Hansamu: 657 titik kartu diangkat dan diselipkan ke belakang telinga.
      - Pengukur telinga di foto dipisah menjadi `fit.ear_hair(rgb, lm)`.
    - Ekspor uji game: `HASIL/_prototipe_rakit/Hansamu (tahap 3 telinga)`.
  - Belum dipasang ke Kualitas tinggi: siluet depan belum bisa membedakan hasil rakit dari kandidat tunggal, dan 5 dari 6 pemain tidak perlu dirakit.
- **Tahap 2 rencana rambut: fondasi rakit rambut yang aman (`rakit.py` baru, `dev/test_rakit.py`)**:
  - `rakit.merge(A, B, hasil, id)`: rambut dari dua wajah yang dibangun dengan ID pemain yang sama. Kartu atas dan poni diambil dari A, kartu samping, belakang dan tengkuk dari B, dengan pita tumpang 2,5 cm. Pembagian ini sama dengan prototipe yang lolos di game (hansamu 30916); sambungan berbasis cakupan kartu menyusul di tahap 3.
  - **Nama tekstur bebas bentrok**: semua tekstur kartu B (selain `face_*`) diberi awalan `rakit2_`. Awalan ini tidak dipakai satu pun dari 12.956 wajah donor Garuda.
    - Prototipe hanya mengganti nama `hair_parts*`. Donor yang punya `hair2_parts` / `hair3_parts` sendiri (Betinho B = 162752) akhirnya menunjuk ke file yang tidak ada, sehingga kartu tampil abu-abu di game.
  - **Cek tekstur** `rakit.missing_textures`: setiap tekstur yang dirujuk model wajah harus ada di `sourceimages` pemain itu dan memakai ID pemain itu; `merge` gagal dengan daftar file bila ada yang hilang. Pada prototipe lama cek ini langsung menemukan 4 file `hair2_parts` Betinho yang hilang. Preview aplikasi tidak bisa melihatnya karena kartu bertekstur hilang dilewati.
  - **Warna disamakan**: tekstur helai B digeser ke warna helai A (rata-rata LAB berbobot alpha dan sebaran kecerahan). Kartu transfer di kedua sisi digambar dengan material helai biasa.
  - Uji: Betinho (173149 + 162752) dan hansamu (176004 + 68354) lolos cek. `dev/test_rakit.py` menguji cek tekstur (file hilang dan ID salah). Ekspor uji game `HASIL/_prototipe_rakit/Betinho (tahap 2)`: **dikonfirmasi normal di game oleh pengguna** (depan, samping, belakang; tidak abu-abu), sekaligus bukti nama `rakit2_` dimuat game.
  - Belum di UI (tahap 3). Volume dan potong poni masih skrip prototipe.
- **Tahap 1 rencana rambut: Kualitas tinggi kini menilai pola rambut dari belakang, AI Adaptif dihapus dari UI (`hairgen.py`, `fit.py`, `gui.py`, `batch.py`, `dev/smoke_gui.py`)**:
  - Masalah: render-banding hanya membandingkan siluet depan, jadi buta tekstur. Luiz Gustavo mendapat 129075 (siluet 0,821, terbaik), padahal dari samping/belakang bermotif kepang/cornrow. Motif itu datang dari susunan kartu, bukan dari tekstur helai donor, sehingga harus diukur dari render.
  - Baru `hairgen.rendered_back_busyness`: kontras terang-gelap skala menengah di piksel rambut pada render tampak belakang, relatif terhadap kecerahannya. Rambut polos 0,02–0,04; keriting, gimbal dan kepang 0,05–0,09.
  - `fit.finish_hair_best`: bila foto tidak terbaca keriting/gimbal, kandidat dengan pola belakang > 0,05 + 0,03·p_curly kehilangan 0,10 skor siluet. Log mencetak `silhouette … pattern … -> skor`.
  - Uji Kualitas tinggi 7 foto:
    - Luiz: 129075 → 114721 (rambut pendek polos, tanpa motif);
    - Betinho, Oluwasegun (gimbal, tanpa penalti), cisse dan 238282 (keriting), serta 86745912 dan simon graves (pirang, pola 0,027–0,046): tidak ada penalti yang mengubah pilihan.
  - **AI Adaptif (Mode 1) dihapus dari Tab 02 dan Batch**; pilihan tinggal Donor Library dan AI Hybrid 3D. Proyek lama bermode AI Adaptif dibuka sebagai AI Hybrid 3D. Baris "Arah sisiran AI" disembunyikan (hanya dipakai jalur cadangan from-scratch). Kode Mode 1 tetap ada untuk baris perintah lama.
  - Smoke test GUI 22/22.
- **Rambut AI Hybrid 3D (Mode 2): pemilihan topologi yang lebih tahan foto asli (`hairsculpt.py`, `fit.py`, `gui.py`, `lang.py`, `dev/smoke_gui.py`)**:
  - Diukur pada 39 foto berlabel (19 set uji + 20 Arema): kepala jaringan PES-HairNet hampir tidak bisa membaca keriting pada foto asli (Betinho 0,08; 2e0b4680 0,04; Pablo 0,04) dan membaca kepala botak sebagai "ditarik ke belakang" 0,92.
  - **Gerbang keriting lunak**: penalti -0,14 untuk topologi keriting kini sebanding dengan keyakinan (koherensi helai skala halus + kepala jaringan); foto yang ragu tidak lagi menghukum rambut keriting. Hasil visual: Walisson, Matheus, careca dan 62be44da lebih mirip; b5a71a21 memburuk (pilih manual).
  - Foto "ditarik ke belakang" tetap memakai aturan lama (-0,14 untuk topologi keriting): atas rambut yang licin tidak bisa dibaca keritingnya (62be44da sempat mendapat gimbal terurai).
  - **Uji penuh 39 foto Mode 2 (v1.0.2 vs baru)**: rata-rata SegIoU 0,656 → 0,654, rambut dE 8,9 → 9,2, kulit & bentuk tetap. 32 foto memakai topologi yang sama. Berubah: botak, careca, Walisson lebih mirip; Nicola setara; b5a71a21 & Matheus campuran (Matheus: bentuk lebih mirip, warna keabu-abuan). Lembar: `dev/testset/hasil/uji_penuh_mode2_1..4.jpg`.
  - **Mullet & rambut panjang yang dari depan tampak pendek**: rambut di samping leher di bawah garis telinga (peta kanonik baris 44–60) kini juga membuat foto terbaca panjang. Di 39 foto berlabel, semua rambut pendek/sedang bernilai 0,000; hansamu (mullet) 0,089. hansamu: 176004 (pendek) → 68354 (berponi dengan ekor di tengkuk).
  - Flag keriting dari probe lama kini butuh bukti tekstur (`p_curly ≥ 0,15`): hansamu & 116934015 (lurus, bukti 0) tidak lagi dibaca keriting; semua foto keriting berlabel tetap ≥ 0,56. Salah baca gaya di 39 foto: 13 → 11.
  - **Opsi "Kualitas tinggi" (render-banding, `hair_rb`, mati bawaan; Tab 02 & Batch)**: saat AI pilih otomatis, 6 kandidat topologi teratas dibangun semua (folder sementara di folder kerja, lalu dihapus) dan yang siluet rambut hasil rendernya paling mirip foto dipakai; kandidat lain hanya dipakai bila unggul > 0,01 (`fit.finish_hair_best`). Uji konsep pada 9 foto sulit: pilihan cocok dengan penilaian mata 6/9, sedangkan pilihan pertama AI 1/9 (DINO 4/9, gabungan 4–5/9). Uji 10 foto end-to-end: Dwiki, Betinho, Luiz, Matheus jelas lebih mirip, hansamu sedikit; Dedik, botak, gettyimages setara; tidak ada yang memburuk. Tambahan waktu ±2 menit per wajah.
  - **Kategori botak**: tanpa rambut di atas, samping dan dahi → topologi Konami botak sungguhan (cakupan rambut < 2%), bukan cangkang buzz berbulu yang meninggalkan belang di samping/belakang kepala (botak.webp: 35113 → 919).
  - **Pilih manual + pahat AI**: di Tab 02 daftar & strip rambut tetap aktif saat AI Hair menyala. Item pertama = "AI pilih otomatis"; donor lain dipakai sebagai topologi yang tetap dipahat & diwarnai AI ke foto (Betinho: 165035 seperti pilihan manual pengguna). Sebelumnya Mode 2 selalu menimpa pilihan manual.
  - `pick_best_topology` mengembalikan `ranked` (60 kandidat), `p_curly`, `is_bald` dan angka fitur foto (`feat`) untuk audit.
  - Checkpoint sebelum pekerjaan ini: tag `checkpoint-pra-opsi1`.
- **Tambalan tengkuk pada fade barber Mode 2 (`hairsculpt._apply_photo_skin_fade`)**: blur, penutupan mask dan isian kulit kini dihitung dengan bungkus horizontal UV (u=0 adalah u=1 di garis tengah belakang kepala). Sebelumnya dua belahan tengkuk mendapat isian berbeda, jadi muncul tambalan terang bertepi vertikal tajam dan pita gelap di tengkuk (b5a71a21 / donor 144063, laporan "Daryl"). Isian kulit kini diambil dari kulit leher di sekitar area fade saja. Diagnosa: tambalan hilang hanya bila fade dimatikan; bukan dari `clean_orphaned_nape_band`, `conform_nape_to_base`, `soften_high_nape_hairline` maupun `beard.neck_ink`.
- **Lukisan rambut terputus di dahi (Mode 2, `hairsculpt.py`)**:
  - `_protect_bare_forehead_skin` (dan pelengkung garis rambut di dalamnya) hanya memanggang mesh kulit pertama `face_high`, yaitu cincin leher (#0). Dahi ada di mesh #2, jadi pengaman ini tidak pernah menyentuh dahi. Kini semua mesh kulit wajah dipanggang (`_face_skin_bake`).
  - Langkah baru `_clear_uncovered_hairline_paint` di akhir `sculpt_to_photo` (base template): setelah kartu 3D final, lukisan rambut donor di dahi / tepi garis rambut yang tidak tertutup kartu mana pun dari kamera foto (uji kedalaman) dan yang di foto adalah kulit, dihapus menjadi kulit. Luiz (144167): ikal lukisan yang tertinggal di bawah poni yang dipahat naik hilang; 16497807: lukisan di sela poni terbelah menjadi kulit; Julian, Syahrul, gettyimages, Betinho tidak berubah tampak.

## `v1.0.2` (2026-11-28) — Percepatan ~3×, Batch Generate Pro, Studio Editor Pro, Multi-Sudut v2, Two-Tone Ombre & Perbaikan Anatomi In-Game

- **Perbaikan Anatomi Tengkorak Belakang (*Occiput*), Donor Poni Gelap, Bulu Dagu Halus & Audit Bahasa Penuh (`fit.py`, `hairsculpt.py`, `beard3d.py`, `lang.py`, `viewport.py`, `gui.py`, `objbridge.py`)**:
  - **Fix Kepala Belakang Melonjong ("Conehead") & Poni Dahi (`fit.py`)**:
    - Melindungi `crown_gap()` dari salah picu kompresi tengkorak `head_auto = -12 mm` saat poni tebal menutupi kulit dahi (`want_skin < 0,14`, seperti Emanuele Borsani `181481`), sambil tetap mempertahankan kompresi otomatis pada kepala yang sungguh lebih tinggi dari foto.
    - Memperluas `conform_nape_to_base()` meliputi seluruh lengkung belakang kepala (*nape* + *upper occiput* secara *inward-only* mengikuti tengkorak *base*), mengunci 100% seluruh `61/61` vertex *seam* wajah (`0,00 mm` celah) dan menggerakkan *head shell* + *hair cards* secara kaku 100% tanpa menembus kulit — mengoreksi tonjolan occiput belakang Borsani dari **`-10,3` s/d `-17,6 mm`** menjadi **`+0,2` s/d `-1,8 mm`** dengan nol regresi pada Castiello (`180311`).
  - **Fix Salah-Buang Donor Poni Gelap di Filter Bandana (`hairsculpt.py`)**:
    - Menyempurnakan cabang cek tekstur 2D `_detect_photo_headband_free()` agar membedakan bandana gelap sejati (diapit area lebih terang di atas *dan* bawahnya) dari cat rambut poni gelap alami — donor poni gelap seperti `113409` & `173123` tidak lagi terbuang (Borsani otomatis memilih `#1 113409`, sementara donor berbandana asli `148231` & `122522` tetap 100% tersaring).
  - **Fix Bulu Dagu Halus Remaja (`beard3d.py`, `fit.py`)**:
    - Mencegah *auto-graft* jenggot 3D (`chin < 0,34`) maupun *overpaint* / preset *goatee* gelap (`chin < 0,30`) pada bulu dagu sangat tipis tanpa kumis & rahang agar dagu tetap alami mengikuti proyeksi foto asli.
  - **Audit Bahasa Inggris Penuh (`lang.py`, `viewport.py`, `gui.py`, `objbridge.py`)**:
    - Menerjemahkan 23 teks sisa pada widget *live* (`Main` + `BatchDialog`, label slider `shape.py`, badge `SEBELUM`/`SESUDAH` OpenGL, galat `objbridge.py`, tooltip mata/jenggot/kaki) → **0 kebocoran teks** pada mode English.

- **Gelombang 2 — Studio Editor Pro (Before/After, Undo Terpadu, Blender `.obj` Bridge, Multi-Layer Tab 04), Multi-Sudut v2, Two-Tone Ombre & Kontrol Telinga/Tengkuk**:
  - **Poin 7 — Studio Editor Pro (`viewport.py`, `objbridge.py`, `texedit.py`, `tex_editor.py`, `gui.py`, `icons.py`, `lang.py`, `packaging/facebuilder.spec`)**:
    - **Tab 03 Belah Layar Sebelum / Sesudah (`B/A`) & Undo/Redo Terpadu (`Ctrl+Z`/`Ctrl+Y`)**: *split-screen* OpenGL `GL_SCISSOR_TEST` dengan garis pemisah yang dapat diseret langsung di viewport 3D (`SEBELUM` baseline awal vs `SESUDAH` editan *live* bentuk + warna + sculpt), serta riwayat Undo/Redo 40 tingkat yang mencakup *sculpt*, seluruh slider bentuk/rambut, maupun warna.
    - **Blender Bridge (`.obj` Export & Import — `objbridge.py`)**: tombol **`Blender`** di Tab 03 untuk mengekspor `face_high.fmdl` + `hair_high.fmdl` + `.mtl` + seluruh tekstur PNG siap buka di Blender, serta mengimpor balik `.obj` hasil sculpt Blender dengan validasi jumlah & urutan vertex ketat + hitung ulang normal mulus (`fmdl.set_normals`).
    - **Tab 04 Multi-Layer Non-Destruktif (`texedit.py`, `tex_editor.py`, `gui.py`)**: panel **`LAYER EDITAN`** ala Photoshop (bawaan 3 layer siap pakai untuk wajah: `Kulit / Retouch`, `Jenggot`, `Tato / Bekas Luka`, ditambah `+ Layer`, Duplikat, Urutan `▲/▼`, Ganti Nama 2× klik, Hapus, sakelar tampil/sembunyi, dan slider `Opacity layer` 0–100%) — tersimpan utuh di dalam `.npz` yang sama sambil tetap 100% kompatibel mundur dengan proyek lama & `fit.py`/`texedit.py bake`.
  - **Poin 4 — Multi-Sudut v2 (`fit.py`, `texproj.py`, `gui.py`, `batch.py`, `lang.py`)**:
    - Menambahkan opsi *opt-in* (**MATI bawaan**, 0% mengubah kalibrasi 1-foto & multi-sudut bawaan) **`Ikuti siluet rambut foto samping/belakang (gondrong/mullet)`** di Tab 02 & Batch untuk mengaktifkan pahatan rambut 3D dari foto samping 90° serta penyelarasan panjang rambut belakang dari foto 180° (`fit.sculpt_back_hair_180`).
  - **Poin 5 & Poles Castiello — Two-Tone Ombre, Buka Telinga & Tengkuk Alami (`texproj.py`, `hairshape.py`, `viewport.py`, `fit.py`, `gui.py`, `lang.py`)**:
    - **Warna 2-Tone / Ombre (Akar → Ujung)** *live* di shader OpenGL Tab 03 maupun bake `hair_parts_bsm_alp.ftex` (`Warna ujung`, `Kuat ombre`, `Batas akar/ujung`).
    - Menambahkan 3 slider bentuk rambut langsung di Tab 03 (`hairshape.py`): **`Buka telinga (angkat rambut samping)`**, **`Garis rambut belakang (turun/naik)`**, dan **`Kerapatan poni ke dahi`**.
    - Menambahkan `fit.clear_exposed_ears()` (otomatis mengangkat helai rambut samping yang menutupi telinga apabila kedua telinga terlihat terbuka jelas di foto depan) & `fit.soften_high_nape_hairline()` (menurunkan garis rambut belakang secara alami ~8–10 mm pada potongan non-high-fade agar menyatu natural di belakang daun telinga).

- **Perbaikan Cacat *In-Game* PES 2021 — Tengkuk Belakang Rambut & "Mata Ganda" (`fmdl.py`, `fit.py`, `texproj.py`, `portrait.py`, `facediff.py`)** *(AI Hair tetap 100% terkunci — 0 perubahan pada `hairsculpt.py`, `hairmatch.py`, `peshair.py`)*:
  - **Fix Garis Lipatan & Tonjolan Tengkuk Belakang (`fmdl.py`, `fit.py`)**:
    - Menambahkan `fmdl.normals()` & `fmdl.set_normals()` (`dtype == 2`, *half4* `<4e` / *float3* `<3f`, teruji *round-trip* identik bit-per-bit) agar normal vertex tengkuk selalu ikut diperbarui saat geometri tengkuk dirapikan.
    - Menambahkan `fit.conform_nape_to_base()` untuk menyelaraskan profil tengkuk bawah `hair_high.fmdl` donor rambut panjang (seperti donor `121860` yang tengkuk tersembunyinya melengkung masuk `+11 mm` lalu menggelembung `-13 mm`) mengikuti kurva tengkuk alami *base*, sambil mengunci 100% seluruh 24 vertex sambungan `face_high ↔ hair_high` di belakang telinga & leher (`max_gap = 0,035 mm`, nol celah samping).
    - Menambahkan `fit.clean_orphaned_nape_band()` (*self-detecting* per irisan sudut tengkuk belakang) yang membersihkan garis gelap sisa rambut bawah donor & ridge *normal map* `face_nrm.ftex` yang terjepit di bawah area *fade* bersih (tanpa pernah menyentuh rambut panjang alami yang menyambung utuh), lengkap dengan *wrap-padding* `u = 0 ↔ 1` dan pori kulit alami dari `base_tex`.
  - **Fix "Mata Ganda" / Bola Mata Melotot *In-Game* (`portrait.py`, `facediff.py`, `texproj.py`, `fit.py`)**:
    - Menjaga pusat bola `portrait.eyeballs()` agar tidak melenceng akibat strip `eyeOcclusion` kelopak atas yang sempit dan menjangkarkan tinggi bola mata acuan pada kelopak atas–bawah asli *base* di `facediff.iris_fix()` (`IRIS_MAX = 1,2 mm`) — memperbaiki pergeseran vertikal bola mata *in-game* (`face_diff.bin`) Castiello (`180311`) dari **`R = -2,47 mm, L = -1,44 mm`** (melotot turun) menjadi **`R = -0,25 mm, L = +0,42 mm`** (pas natural).
    - Menambahkan `texproj.eyelid_zone()` + `texproj.base_eyelids()` di `fit.py` untuk mengganti khusus lipatan kelopak mata UV tersembunyi (ketat di bawah alis) dengan anatomi kelopak mulus asli *base* yang disamakan warnanya ke kulit sekitar — menghapus total kipas garis bulu mata putih/hitam melar yang sebelumnya muncul saat pemain berkedip atau melirik di dalam game.

- **Gelombang 1 — Percepatan Pipeline *Lossless* (~3× Lebih Cepat), *Persistent Worker* & Batch Paralel 2-Worker, Poles Foto Sulit, *Light Stubble* + Strip Jenggot 3D, & Preset Pencahayaan Stadion Fox Engine** *(AI Hair tetap 100% terkunci — 0 perubahan pada `hairsculpt.py`, `hairmatch.py`, `peshair.py`)*:
  - **Poin 8A & 8B — Percepatan *Lossless* & *Persistent Worker Daemon* (`raster.py`, `portrait.py`, `library.py`, `ftex.py`, `body.py`, `depthface.py`, `fit.py`, `export.py`, `texedit.py`, `worker_daemon.py`, `gui.py`, `batch.py`, `facebuilder.py`, `packaging/facebuilder.spec`)**:
    - Vektorisasi *chunked bbox* pada `raster.rasterize` + *cache* read-only `uv_bake`, vektorisasi *O(N) layer-rank* + *multi-threaded turnaround/miniface* pada `portrait.py`, *binary rank cache* (`library/rank_cache.npz`), paralel *mipmap DXT5+zlib* (`ftex.py`), *disk cache* skor tato tubuh (`library/body_ink_cache.json`), penyetelan *thread* ONNX (`depthface.py`), serta penghindaran hitung ulang `synthesize_face_nrm`/`srm` dan `load_scene` ganda pada `fit.py`.
    - Menambahkan **`worker_daemon.py`** (*persistent worker* untuk mode dev maupun `OkarinFaceGeneratorWorker.exe`) yang menjaga MediaPipe, Depth Anything V2, DINOv2, FLAME, *hair bank*, dan `library` tetap hangat di RAM lintas langkah (`prep → rank → fit → portrait → export`) dan lintas pemain Batch, ditambah opsi **`Paralel: 1 worker / 2 worker ★`** di jendela *Generate Massal*.
    - **Benchmark 2 pemain AI Hybrid 3D**: turun dari **`175,19 dtk` → `62,10 dtk` (1 worker, `2,82×`) / `58,64 dtk` (2 worker, `2,99×`)**, dengan pemain hangat hanya **`~27,4 dtk`** (dari `97,4 dtk`, **`3,56× lebih cepat`**) dan uji presisi piksel *lossless* **`p99 = 0,0`** (`mean_diff = 0,008`).
  - **Poin 2 — Foto Sulit & Poles Tekstur Wajah (`texproj.py`)**:
    - Menambahkan `neutralize_socket_shadows()` berbasis pita *Lab L_low* murni untuk mencerahkan bayangan cekungan bawah mata/sudut mata dalam, bayangan bawah hidung (*philtrum*), dan lipatan senyum *nasolabial* tanpa menyentuh pori kulit (*L_hf*), bulu mata, alis, lubang hidung, maupun kumis/jenggot (0% efek *waxy*).
    - Menambahkan `upsample_small_photo()` (*Lanczos 4* + *bilateral de-block* lembut untuk foto sangat kecil `< 200 px` + restorasi detail *Lab-L* terkendali) otomatis khusus foto berwajah kecil (`< 340 px`) tanpa mengubah foto HD.
  - **Poin 3 — Deteksi *Light Stubble* & Strip Kandidat Jenggot 3D Tab 02 (`beard.py`, `gui.py`, `lang.py`)**:
    - Menyempurnakan `beard.photo_beard()` & `is_goatee()` dengan sinyal kroma dingin/netral (`dC`), batas erosi dagu bawah untuk *goatee* mungil, serta deteksi *blonde/light jaw stubble* (`jaw_grain >= 1.8` & `jaw_dc >= 5.0`) — menangkap penuh `simon graves` (*full blonde stubble*), `balentine`, `cisse`, dan `62be44da` dengan **0 *false positive*** pada seluruh foto uji klimis.
    - Menambahkan strip thumbnail horizontal klik-instan **`KANDIDAT JENGGOT 3D CEPAT`** (`beard_strip`) di Tab 02 (otomatis tersembunyi bila wajah klimis).
  - **Poin 1 — Preset Pencahayaan Stadion Fox Engine (`viewport.py`, `gui.py`, `batch.py`, `lang.py`)**:
    - Menambahkan shader PBR 3-mode (**`Studio`** netral, **`Siang`** matahari atas + *sky fill* + pantulan rumput, **`Malam`** lampu sorot ganda stadion + *rim light* + kilap keringat SRM) beserta pemilih 1-klik di **Tab 03 Context Bar** dan **Batch Live 3D Inspector / Pop-out 3D**.

- **Upgrade Penuh *Generate Massal* (`batch.py`, `roster.py`, `gui.py`, `lang.py`, `dev/smoke_gui.py`) — Paritas 100% dengan Studio Utama**:
  - **Dukungan Multi-Sudut 2–4 Foto & Lembar *Contact Sheet* 2×2 Otomatis**:
    - Menambahkan tombol **Tambah Folder Pemain…** (1 klik mengimpor folder skuad berisi subfolder per pemain 1–4 sudut, atau 1 folder pemain), editor sudut per baris (**`Sudut`** / `AngleEditorDialog`), serta **Drag & Drop** foto maupun folder langsung ke tabel antrean.
    - Setiap baris otomatis melewati tahap **`fit.py prep`** untuk membelah lembar 2×2 4-sisi secara otomatis, memilih sudut paling menghadap depan sebagai foto utama, meneruskan sudut lainnya via `--extra`, dan menyimpan seluruh foto sudut ke proyek akhir (`proyek\<Nama> (<ID>)`).
  - **Pemilihan ID Terintegrasi (`Player.bin` + Excel/CSV/TXT)**:
    - *Auto-match* otomatis memakai `Player.bin` Tab 07 saat foto/folder ditambahkan, menu **`Cocokkan ID…`** (1 klik dari `Player.bin` Tab 07 atau muat file lain), tombol cari **`🔍` per baris** (`gui.Main.pick_player_dialog`), serta optimasi **`roster.match()` ~400× lebih cepat** (`< 25 ms` pada database `Player.bin` 135.094 pemain).
  - **Paritas Penuh Opsi Pipeline Studio**:
    - Pilihan langsung **Mode Rambut** (`Donor Library` / `AI Adaptif` / `AI Hybrid 3D ★`), **Fade Samping** (`Otomatis / Mati / Low / Mid / High`), **Jenggot 3D otomatis** (`--beard auto`), **Engine 3D** (`AI Depth + FLAME 2023 + Profil 90°`), **Bola mata sendiri**, **Miniface** (`Render 3D` vs `Potongan foto asli`), 3 mode output (**Simpan Proyek saja / Export ZIP ke `HASIL\` / Export & Install ke Sider**), *progress bar* live, ikon *Tabler Crisp Thin*, dan fitur *Resume* (**Lewati baris yang sudah Selesai**).
  - **Panel Inspeksi 3D Live, Pop-out 3D, Round-Trip Studio (`Edit 3D` / `Edit Tekstur`), & Export Massal Lulus QC**:
    - Panel kanan interaktif langsung di jendela *Generate Massal* (`QSplitter`): klik baris (`↑ / ↓`) untuk memutar **3D Live** (*orbit*, tombol kamera cepat, *Wireframe*, *Compare: Side by Side / Overlay*), tab **Turnaround & Miniface**, serta tombol **Perbesar 3D** (*pop-out* jendela besar).
    - **Alur QC Cepat**: tombol **`✔ Lulus QC`** (pintasan `Spasi`), **`Ulang Baris`** (generate ulang 1 baris saja), serta 1-klik **`Edit 3D (Tab 03)`** & **`Edit Tekstur (Tab 04)`** tanpa pop-up konfirmasi timpa — dilengkapi tombol **`← Kembali ke Batch`** di header utama dan **auto-sync otomatis** ke `proyek\` + refresh preview Batch saat user menekan `TERAPKAN` / `SIMPAN EDITAN`.
    - **Export Massal Pasca-QC (`Export Lulus QC (N)`)**: pilih 1 klik **Export ZIP ke `HASIL\`** atau **Export & Install ke Game (Sider)** khusus untuk semua pemain yang sudah disetujui (`✔ Lulus QC`), termasuk hasil polesan tekstur/3D terbaru.

## `v1.0.1` (2026-11-28) — Patch Perbaikan & Modernisasi Ikon UI (*Tabler Crisp Thin*)

- **Modernisasi Ikon UI ke Vector SVG *Tabler Crisp Thin* (`icons.py`, `gui.py`, `picker.py`, `lang.py`, `packaging/facebuilder.spec`, `packaging/THIRD_PARTY_NOTICES.txt`, `dev/smoke_gui.py`)**:
  - Menambahkan modul `icons.py` (53 ikon vector SVG 24×24 bergaya **Tabler Crisp Thin** 1,5px *MIT License*, dirender 2× HiDPI lewat `PySide6.QtSvg` dengan *LRU cache*, 0 dependensi tambahan).
  - Mengganti seluruh emoticon lama di tombol aksi (Tab 01–07, Header Bar, Log Drawer, dialog `picker.py`), **Tab 03 Sculpt Rail ala Blender** (`QToolButton` ikon di atas label pintasan `G/D/I/S/180°/WIRE/SYM/PTS`), **Tab 04 Photoshop Texture Rail** (`S/R/B/I/E/H/T/G`, Pan, Zoom, Link W/H), *slider reset*, serta memasang ikon vector monokrom modern pada seluruh **7 menu Sidebar navigasi kiri**.
  - **Auto-tint 5 Tema Okarin**: seluruh ikon (termasuk status aktif, hover, checked, dan disabled) otomatis menyesuaikan warna kontras ke-5 tema (*Cobalt Blue, Emerald Studio, Crimson Red, Amber Pro, Monochrome*) secara *real-time*.
  - Menambahkan `'icons'` & `'PySide6.QtSvg'` ke `packaging/facebuilder.spec` serta kredit lisensi `Tabler Icons (MIT)` ke `packaging/THIRD_PARTY_NOTICES.txt`.
- **Patch Pasca-`v1.0.0` (Pemilihan Player ID Opsional dari `Player.bin`, Fix Tab 03 `Compare: side by side`, & Fix Duplikat Mata di Kelopak Atas — `roster.py`, `gui.py`, `batch.py`, `lang.py`, `viewport.py`, `texproj.py`, `catatan.md`)**:
  - **Pemilihan ID Otomatis Opsional dari `Player.bin` PES 2021 (`roster.py`, `gui.py`, `batch.py`, `lang.py`)**:
    - Menambahkan pembaca `Player.bin` PES 2021 (`WESYS` *zlib* maupun *uncompressed* 312-byte/pemain; teruji membaca **135.094 pemain** dalam `~0,5 dtk` dengan pencarian instan **`~28 ms`** lewat ID, Nama Pemain, atau Nama Punggung).
    - **100% Opsional sesuai patch**: pengguna tetap bebas mengisi Nama & Face ID secara manual di Tab 01, atau mengatur file `Player.bin` patch masing-masing di **Tab 07 Pengaturan** (`Database pemain PES (Player.bin — opsional)`) lalu memakai tombol **`🔍 Cari ID dari Player.bin…`** (plus *auto-fill* otomatis bila nama file foto cocok persis dengan nama pemain & kolom ID masih kosong). `Generate Massal` (`batch.py`) juga otomatis mendukung `.bin`.
  - **Fix Bug Visual Tab 03 `Compare: side by side` Tidak Menampilkan Foto Asli (`viewport.py`)**:
    - Mengembalikan state OpenGL penuh sebelum `QPainter(self)` (`disableAttributeArray` seluruh 4 atribut termasuk `tan`/`uv`, `glDisable(GL_DEPTH_TEST)`, `glActiveTexture(GL_TEXTURE0)`, dan `glViewport` penuh) sehingga foto asli kembali tampil penuh dan tajam pada mode **Bandingkan: berdampingan** maupun **tumpuk foto**.
  - **Fix Duplikat Mata / Rembesan Sklera-Iris pada Tekstur Kelopak Atas (`texproj.py`)**:
    - Menambahkan `erase_eye_openings(rgb, lm)` lokal sebelum proyeksi `cv2.remap` untuk mengganti piksel sklera putih, iris/pupil gelap, dan pantulan cahaya (*catchlight*) **khusus di dalam bukaan mata foto** (`facediff.EYE_CONTOURS`) dengan warna kulit kelopak atas–bawah yang diekstrapolasi halus dari tepi kelopak pemain itu sendiri — menghilangkan total garis putih/pupil ganda di kelopak atas (*bearded* & *blonde*) tanpa menyentuh fitur wajah lain, arah tatapan iris, maupun rambut AI.
  - **Dokumentasi Roadmap (`catatan.md`)**: mencatat seluruh rencana penyempurnaan pasca-`v1.0.0` (`v1.0.1` / `v1.1.0` / `v1.2.0`).

## `v1.0.0` (2026-11-28) — Rilis Utama (Studio Editor, AI Hair Hybrid 3D, Pori PBR 1024px, & Tekstur Multi-Sudut 2–4 Sudut)

- **Logo Resmi, Audit Pra-Rilis, & Pengemasan Rilis `v1.0.0` (`gui.py`, `packaging/facebuilder.spec`, `packaging/app_icon.ico`, `packaging/app_logo.png`, `packaging/README_RELEASE.md`, `packaging/THIRD_PARTY_NOTICES.txt`)**:
  - Memasang logo resmi heksagon merah-hitam Okarin sebagai ikon berkas `.exe` (`OkarinFaceGenerator.exe` & `OkarinFaceGeneratorWorker.exe`), ikon jendela/taskbar Windows (`SetCurrentProcessExplicitAppUserModelID`), serta lencana *brand* di *sidebar* kiri GUI.
  - Melengkapi daftar modul eksplisit di `packaging/facebuilder.spec` (`body`, `mouth`, `silhouette`, `cpk`, `picker`, `tex_editor`, `viewport`, `lang`, `version`, `render` + aset `packaging/app_logo.png` & `app_icon.ico`) agar nol galat *lazy-import* pada build PyInstaller *offline*.
  - Memperbarui panduan pengguna `packaging/README_RELEASE.md` dan `packaging/THIRD_PARTY_NOTICES.txt` secara menyeluruh untuk rilis resmi `v1.0.0`.
- **Penyempurnaan Tekstur Multi-Sudut `2–4 Sudut` (`Depan + Samping 90° Kiri/Kanan + Belakang 180°`) dengan Nol Perubahan pada 1 Foto Depan (`silhouette.py`, `texproj.py`, `fit.py`, `beard3d.py`, `hair.py`, `viewport.py`)** *(AI Hair tetap terkunci di `dfdac23` & jalur 1 foto depan teruji `max_diff = 0/255` identik *bit-for-bit* pada `face_bsm_alp`, `face_nrm`, dan `face_srm`)*:
  - **Pemotongan Sel *Contact Sheet* Proporsional 4:3 & Anti-Halusinasi Foto Belakang (`silhouette.split_sheet`, `silhouette.classify`)**: mendeteksi garis pemisah horizontal/vertikal pada lembar foto 2×2 / multi-sudut sambil menjaga lebar sel penuh (`±4 px` pada latar studio lebar agar rasio potret alami `4:3` utuh dan pemilihan donor rambut `Matheus Blade` kembali ke *native Konami taper-fade* `128685`, bukan lurus/kepang `144737`), serta menambahkan syarat `face_share >= MIN_FACE_SKIN` agar MediaPipe tidak pernah mendeteksi wajah palsu pada foto belakang rambut keriting (`Pablo Oliviera #4`).
  - **Kamera Profil 90° *Multi-Anchor* Anti Salah-Kunci Bibir (`silhouette.profile_camera`)**: mencari jangkar ujung hidung utama di pita anatomis hidung (`24–56%` tinggi wajah) beserta pembanding pita tengah dan memilih skor kontur Huber terendah — memperbaiki kamera profil kiri `Betinho` yang sebelumnya terkunci 60 px terlalu rendah pada bibir bawah (menghapus 100% bercak jenggot nyasar di pipi kiri) sehingga **10/10 kamera 90°** terkunci presisi.
  - **Batas *Tragus* Telinga 3D Aktual, Bebas Bercak Pelipis/Bawah Rahang, & Pelindung Wajah Tengah (`fit.side_views`, `texproj.project`, `hair.transplant`)**: mengganti batas telinga foto 90° dari landmark pipi MediaPipe `234/454` ke *tragus* 3D simetris (`flame.base_tragus`) → cakupan tekstur pipi samping–rahang melonjak (**`Betinho 31,2% → 62,5%`**, **`Julian 44,1% → 67,2%`**, **`Pablo 46,3% → 62,7%`**); mengunci `only_main_side` berdasarkan ketersediaan bobot foto depan (`front_has`) dan bobot efektif `w_eff` (menghapus **100% patahan pelipis berbentuk huruf C** pada `Betinho`, `Julian`, `Matheus`); memperhalus transisi bawah cuping & `jaw_up`; serta membersihkan kebocoran tepi jenggot sudut rahang dari donor rambut berjenggot penuh (`162752` pada `Betinho` klimis) tanpa menyentuh donor klimis (`123919` pada `Ronaldo` 1-foto tetap `0/255`).
  - **Penyeimbangan Warna CIELAB Menyeluruh, *5-Level Laplacian Multiband* *Front ↔ Side*, & `bare_skin` Samping (`texproj.py`)**: menyelaraskan eksposur foto samping ke foto depan khusus di irisan kulit bersih dalam ruang CIELAB + `push_pull`, memadukan transisi *Front ↔ Side* dengan piramida Laplacian 5-level (`0%` garis sambungan), serta meneruskan `side_skin_mask` ke `bare_skin` agar pori 3D `face_nrm` & `face_srm` Poin 4 aktif merata hingga depan telinga (**pori pipi samping `Pablo 0,56 → 4,05` (`7,2×`), `Matheus 1,43 → 3,58`**).
  - **Kunci Penuh AI Hair 1-Foto, Preservasi Jenggot Samping + *Alpha* Pipi Bersih, Warna Jenggot 3D Hitam Alami, Tengkuk 180°, & Fix *Alpha-Blend* `fox_head_shell` 3D Viewport (`fit.py`, `beard3d.py`, `silhouette.back_camera`, `texproj.back_photo_mask`, `viewport.py`)**:
    - Mengunci `hairsculpt.sculpt_to_photo(..., extra_photos=())` agar AI Hair pada mode 1, 2, maupun 4 sudut **100% mengikuti kalibrasi 1-foto emas yang terkunci** (memulihkan rambut keriting belakang `Betinho` `fade=none` dan `fade=low` `Ronaldo` tanpa potongan tengkuk aneh).
    - Mempertahankan jenggot samping & garis pipi asli dari foto 90° (`side_cov`) serta membersihkan sisa *alpha* `fox_head_shell` di kulit pipi bersih, dan memperbaiki `beard3d.recolor()` (mengukur 15% piksel tergelap + *guard* jenggot gelap netral + persentil ke-75 helai tipis) agar jenggot 3D `Julian Guevara` (`167633`) tidak lagi terwarnai putih-merah muda `#C9A197` melainkan hitam pekat alami (`beard3d_bright = -36`).
    - Memperbaiki *alpha-blending* OpenGL di `viewport.py` (`glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)` + pencahayaan PBR identik `hasNrm > 0.5` pada `fox_head_shell_mat`) yang sebelumnya menurunkan *framebuffer alpha* ke `< 1,0` sehingga kompositor premultiplied Qt menerangkan pinggiran semi-transparan `fox_head_shell` `1,33×` → menghilangkan **100% garis pucat bergerigi** di atas telinga & tengkuk belakang **Julian** serta sepanjang garis fade dahi–pelipis–tengkuk **Matheus**!
    - Memanfaatkan foto ke-4 (`Belakang 180°`) khusus untuk kulit tengkuk bawah polos (`hair_weight < 0,12`) tanpa menyentuh rambut AI.

- **Poin 4 — Kualitas Tekstur Normal/Pori 3D, Lighting/SRM Wajah, Ekor Alis Pelipis, Jambang, & Live PBR Viewport (`texproj.py`, `beard.py`, `hair.py`, `fit.py`, `viewport.py`)** *(sistem AI Hair tetap terkunci di `dfdac23`)*:
  - **4A — Photo-Driven Multi-Scale Micro-Normal (`face_nrm.ftex`, `texproj.py`, `beard.py`, `fit.py`)**:
    - Menambahkan `nrm_channels()` dan `remap_nrm_layout()` yang otomatis mendeteksi tata letak normal Konami **BC5/RG** vs **DXT5nm/AG** (memperbaiki bug lama di `hair.transplant()` & `beard.py` yang merusak normal DXT5nm seperti `camarda 60744` menjadi merah muda!), serta meningkatkan otomatis `face_nrm.ftex` `512px → 1024px`.
    - Menambahkan `synthesize_face_nrm()` yang melunakkan relief alis/bibir/pori lama milik *base* di area foto lalu menyuntikkan detail multi-skala foto asli (pori pipi & dahi yang diteruskan seragam ke pipi samping/rahang/pelipis, relief helai alis, lipatan vertikal bibir, & kontur halus ekspresi) terkalibrasi ke amplitudo Fox Engine (`Julian hf_std 1,07 → 3,35`, `Pablo 1,56 → 3,47`, `camarda 2,73 → 3,62 (AG murni)`).
  - **4B — Photo-Synced Specular / Roughness / SSS (`face_srm.ftex`, `texproj.py`, `fit.py`)**:
    - Menambahkan `synthesize_face_srm()` untuk menyinkronkan peta kilap/kekasaran Fox Engine: menghapus bekas jenggot/alis *base* lama (`camarda`, `Pablo`), menyeimbangkan kilap T-zone dahi/hidung (`238282 FH 151 → 129`), memberi kelembapan alami pada bibir (`Syahrul LIP 48 → 70`, `Julian 104 → 124`, `camarda 74 → 98`), menjaga alis/jenggot/rambut *matte*, dan menyamakan kilap pipi samping/leher tanpa batas belang.
  - **4C — Bersih Total Ekor Alis Pelipis (`Syahrul`), Perapian Jambang & Bercak Tulang Pipi/Cuping (`Pablo`), & Anti-Halo *Head-Shell* Alis (`hair.py`, `fit.py`)**:
    - Menambahkan deteksi *connected-component* pulau alis donor di `hair.transplant()` yang menangkap 100% ekor alis panjang donor barat (`59418` di pelipis kanan Syahrul) beserta pembersihan *alpha* & normalnya tanpa menyentuh rambut pelipis.
    - Menambahkan *taper* jambang diagonal rapi khusus wajah klimis (`not bearded`), mengecualikan piksel rambut RGB gelap tanpa *alpha* (`d_dark`, seperti donor `46237` pada Pablo) dari sampel *inpaint* `push_pull` agar tidak menyebar menjadi bercak gelap di tulang pipi, serta membersihkan sisa pulau rambut jambang *base* (`t_hair > 0,06`) yang terperangkap di celah depan cuping telinga (`base 128106` pada Pablo: `L 33/36 → 126/129`, `alpha 233/214 → 0`) tanpa pernah menyentuh lipatan telinga (`alpha=0`), jenggot penuh (`Julian`), maupun *goatee* (`238282`).
    - Membersihkan sisa *alpha* alis lama *base* di `fit.py` agar `fox_head_shell` tidak memunculkan garis pucat mengambang di tepi alis (slider warna alis tetap 100% berfungsi).
  - **4D — Live PBR Normal + Specular/Roughness Shader di 3D Viewport (`viewport.py`)**:
    - Menambahkan komputasi *tangent* per-vertex (`tangents()`) dan shader GLSL *tangent-space normal mapping* (mendukung RG & DXT5nm AG) + *Blinn-Phong specular/roughness* membaca langsung `face_nrm.ftex` & `face_srm.ftex` secara *real-time* di Tab 03 & Tab 05.

- **Penyempurnaan Kualitas Poin 1–3 (`hairmatch.py`, `hairsculpt.py`, `texproj.py`, `library.py`)**:
  - **Poin 1 — Kunci Warna & Preferensi Donor Rambut Pirang/Terang (`hairmatch.py`, `hairsculpt.py`)**:
    - Memperbaiki pembacaan warna rambut foto di `hairmatch.photo_features()` agar rambut pirang tebal dengan *highlight* terang (`top_area >= 1050`, `p25 >= 34`) tidak lagi terpotong sebagai *stubble* tipis gelap (`simon graves` pulih dari `L=40 → L=97`, `116934015` dari `L=37 → L=74`, sementara *buzz* tipis seperti `nicola`/`camarda` 100% utuh).
    - Menambahkan `_bank_visible_labs()` (menggunakan cache `hair_color.jsonl` 8.694 donor) di `hairsculpt.pick_best_topology()` untuk memprioritaskan donor berambut pirang/terang alami saat `ph_L >= 52` → **`simon graves`** otomatis berpindah dari donor gelap `101762` ke donor *native Konami fade* pirang emas **`75891`** (**`ΔE 28,6 → 2,7`**, `IoU 0,759 → 0,781`), sementara seluruh pemain berambut gelap/hitam (`ph_L < 52`) 100% tidak terpengaruh.
  - **Poin 2 — Anti-Bercak Oranye Pipi & *Studio Color-Cast Limiter* (`texproj.py`)**:
    - Memindahkan perhitungan *offset* batas `seam_correct()` dari ruang RGB mentah (`cover > 0,08` yang sempat menyerap latar putih studio lalu menyuntikkan `-G/-B` = oranye neon ke tulang pipi) ke ruang **CIELAB** dengan ambang kulit bersih `cover > 0,38`, filter *skin-like*, dan batas kromatik ketat `±6 Lab`.
    - Menambahkan `dampen_studio_cast()` tepat sesudah *multiband blend* di `texproj.project()` untuk meredam pantulan oranye/amber lokal berlebih pada kulit pipi/dahi polos tanpa menyentuh rona pipi merah muda alami (`simon`), bibir, mata, alis, lubang hidung, atau jenggot → **`camarda`** turun **`-61%` piksel oranye (`18.657 → 7.278`, `Lchk_b 36,2 → 31,0`)** dengan pori tetap tajam.
  - **Poin 3 — Peringkat *Base* Sadar Bukaan Mata & *Glaring Sclera* (`library.py`)**:
    - Menambahkan `eye_metrics()` (di-cache di `library/eye_metrics.json` khusus 15 kandidat teratas) yang mengukur bukaan mata aktual (`eye_ap`) dan rasio sklera putih terbuka (`sclera/ipd²`) dari render berbola mata asli.
    - Memberi penalti terukur (batas `0,0038`) khusus pada *base* melotot dengan sklera putih sangat terbuka dibandingkan foto (`b_ap - photo_ap > 0,035` dan `sclera/ipd² > 3,05%`) → **`Pablo Oliviera`** otomatis melepas *base* melotot **`112794`** (`sclera/ipd² 3,43%`) dan memilih **`128106`** (`0,46%`, mata tenang alami `eyeAp 0,367 → 0,339`, `IoU 0,801 → 0,813`), sementara 7/7 kontrol (`Julian 101455`, `Syahrul 141308`, `Walisson 129508`, `238282 132270`, `camarda 60744`, `simon 124055`, `86745912 159067`) **100% tetap terkunci tanpa regresi**.

### Overhaul Studio Editor (Blender Sculpt + Photoshop Texture Studio), Audit Slider Anatomi, Sakelar Jenggot 2D/3D, & Sinkronisasi Rambut/Hairline

- **Versi Rilis Resmi `1.0.0` (`version.py`, `gui.py`, `lang.py`)**:
  - Naik dari `0.2.0-beta` ke **`1.0.0`** dengan perombakan menyeluruh seluruh panel Editor internal (Tab 01–05) mengikuti gaya studio **Design 1** + **Menu Navigasi Kiri Bisa Disembunyikan (`◧ / ☰`, pintasan `Ctrl+\`)** agar kanvas 3D & editor tekstur lebih lega.
- **Perbaikan Sinkronisasi Warna Rambut & Pemilihan Rambut `4cb434e7` (`gui.py`, `hairsculpt.py`)**:
  - **Fix Warna Rambut Beda (Tab 05 vs Tab 03):** `_sync_from_fitcache()` di `gui.py` kini menyinkronkan otomatis seluruh nilai `hair_*`, `scalp_*`, dan `beard3d_*` dari `fitcache_<id>.npz` (hasil *closed-loop* Option B) kembali ke kontrol warna GUI sebelum `Viewport.set_color()`, sehingga warna rambut di Tab 03, Tab 04, dan Tab 05 **100% identik** (dan tidak tertimpa saat `TERAPKAN`/`EXPORT`).
  - **Fix Pilihan Rambut `4cb434e7` (`hairsculpt.py`):** Menambahkan skor kecocokan *crown thickness span* (`sim_cspan`), menaikkan bobot kecocokan garis dahi (`sim_bot`), serta memberi penalti donor dahi tinggi/undercut tipis (`142116`) saat foto memiliki rambut penuh di dahi/samping → `4cb434e7` otomatis memilih **`181568` (17.174 tris tebal natural, headband 418 tris terhapus bersih, warna hitam terkunci `0x171717`)**.
- **Perbaikan Bercak Putih Ujung Cuping Telinga (`texproj.py`)**:
  - Memperluas kapsul pelindung telinga secara lateral (`|x - cx| > ear_half - 14 mm`) turun ke `-36 mm` di bawah tragus dan memaksakan `max(front_z, ear_z)` pada proyeksi foto samping 90° sehingga tepi background terang foto samping 90° (seperti pada kasus Ronaldo) tidak lagi merembes ke ujung bawah cuping telinga.
- **Peningkatan Akurasi Garis Jidat / Hairline (`hairsculpt.py`)**:
  - Menambahkan **`_warp_forehead_hairline` (32-kolom resolusi penuh)** yang mengekstrak kurva garis rambut dari tepi luminansi kulit-vs-rambut pada foto asli dan menggeser halus tekstur + alpha hairline `face_bsm_alp.ftex` (menjaga 100% helai halus Konami tanpa garis kasar), sekaligus meningkatkan kolom poni 3D di `sculpt_to_photo` dari `16 → 32` kolom hingga sudut pelipis.
- **Overhaul 3D Sculpt ala Blender (`viewport.py`, `gui.py`)**:
  - **Anti-Tembus 180° (`🛡 Front Faces Only` ON default vs `🔓 Tembus 180°`):** Memperketat cek normal kulit (`> 0,16`), menambahkan cek *3D front-hemisphere* untuk rambut & jenggot 3D yang sebelumnya tidak punya cek arah hadap, serta membatasi kedalaman lapisan depan (`18 mm`) saat aktif — kini titik di sisi berlawanan 180° tidak bisa tergeser tak sengaja kecuali pengguna sengaja menyalakan mode tembus 180°.
  - **Jaring Mesh Wireframe ala Blender (`🕸 WIRE`):** Menambahkan *pass* OpenGL `GL_LINES` dengan *depth-bias* ringan dan VBO tepi segitiga yang bisa di-toggle 1 klik di Orbit maupun Sculpt, dilengkapi **Left Vertical Blender Sculpt Rail**, tombol cepat kamera (`Depan / ¾ / L 90° / R 90° / 180°`), dan pintasan `[ ]` ubah radius.
- **Audit & Overhaul Menu Slider (`shape.py`, `hairshape.py`, `gui.py`)**:
  - Memangkas duplikat membingungkan pada Mulut (`12 → 8`), Dagu (menggabungkan `chin_forward`/`chin_length` ke perpindahan dagu utuh bebas cekungan), Mata, Alis, dan Rambut (`18 → 14` di GUI), dengan tetap mempertahankan seluruh kunci lama di `LEGACY_SLIDERS` agar proyek lama 100% kompatibel.
  - Menambahkan **12 slider anatomi esensial baru** bagi pengguna non-sculpt: **Hidung** (*Punuk batang*, *Ujung naik/turun*, *Besar/bulat ujung*), **Mata** (*Canthal Tilt*, *Kantung mata*), **Telinga** (*Ukuran telinga*, *Tinggi posisi telinga*, *Ukuran cuping*), **Rahang & Leher** (*Ketajaman rahang*, *Bawah dagu / Double Chin*, *Tebal/lebar leher*), dan **Dahi** (*Tinggi garis jidat*), dilengkapi **Kotak Cari Slider** + filter **`Esensial` / `Semua`**.
- **Menu Kumis & Jenggot Aktif & Independen (`beard.py`, `texproj.py`, `fit.py`, `gui.py`)**:
  - Menyatukan seluruh kontrol jenggot ke satu kartu teratas **`Kumis & Jenggot`** di Tab 03 → `Tekstur` dengan **4 sakelar ON/OFF independen** (`Jenggot 2D`, `Kumis 2D`, `Jenggot 3D`, `Kumis 3D`) yang otomatis sinkron dari `fitcache` setelah Generate (dan benar-benar mematikan helai 3D otomatis `beard_*` saat dimatikan!), slider ketebalan, serta tombol 1-klik **`✨ Cukur Bersih Semua`**.
- **Redesign UI Editor Tab 01–05 (`gui.py`, `tex_editor.py`)**:
  - **Tab 01 (Foto):** Stage foto besar dengan badge status + bar aksi cepat + filmstrip sudut horizontal + kartu Identitas & Engine 3D.
  - **Tab 02 (Generate):** Top command bar tunggal + segmented mode switcher (`Donor Library | AI Adaptif | AI Hybrid 3D ★`) + 3 kartu pratinjau + strip kandidat cepat.
  - **Tab 03 (Bentuk & Tekstur):** Blender-style top camera/brush bar + vertical sculpt rail + inspector 3 tab (`Bentuk`, `Tekstur`, `Rambut`) + quick color swatches rambut.
  - **Tab 04 (Edit Tekstur — Gaya Photoshop):** Left vertical icon toolbar (10 alat termasuk *Pipet `I`*, *Pan*, *Zoom* & *foreground swatch* + pintasan `S/R/B/I/E/H/T/G`), top dynamic context options bar, kanvas 2D, dan dock kanan 3D Live + drawer kontekstual (Layer / Tato / Galeri Preset Janggut).
  - **Tab 05 (Preview):** Turnaround berbingkai dengan badge sinkronisasi warna + kartu pilihan Miniface + tombol langsung Export.
- **Audit & Penyempurnaan Lanjutan `v1.0.0` (Sinkronisasi Warna Edit Texture, Persistensi Dye Rambut, Engine *Barber Skin-Fade*, & Audit Fitur Menyeluruh)**:
  - **Fix #1 — Warna Rambut/Kulit Kepala Identik di Tab 04 `Edit Texture` (`fit.py`, `gui.py`, `texedit.py`, `viewport.py`)**:
    - Menyimpan ulang `texraw_<id>.png` **setelah** `hairsculpt.sculpt_to_photo()` menyelesaikan *hairline warp*, pembersihan dahi, dan *skin-fade* (sebelum koreksi warna), sehingga tekstur sumber Tab 03 & Tab 04 selalu sinkron.
    - Kanvas 2D Tab 04 (`_show_edit('face')`) kini menampilkan `_face_colored()` (`texproj.adjust` aktif — kulit kepala hitam pekat / warna dye ikut tampil langsung di 2D!), `viewport.py` mendukung flag `final=True` pada `face_bsm_alp.ftex`, dan `texedit.bake()` menumpuk goresan editan **di atas** koreksi warna (sama seperti `final_hair`) sehingga warna kuas asli tetap akurat dan selisih warna 2D vs 3D turun menjadi `≤ 4/255`.
  - **Fix #2 — Pewarnaan / *Dye* Rambut Tidak Kembali Hitam Saat `TERAPKAN` (`texproj.py`, `fit.py`, `gui.py`)**:
    - Menambahkan flag `hair_color_user` di `texproj.DEFAULTS` & `HAIR_GEN`: saat pengguna memilih *swatch* warna cepat atau menggeser slider/dye rambut/kulit kepala di Tab 03, Option B (`fit.py`) **tidak lagi** mereset atau menimpa dengan *auto closed-loop black* saat `TERAPKAN` (`fit.py hair` maupun `fit.make`) — terbukti uji E2E *Blonde Dye* (`0xc29b58`) tetap bertahan emas-pirang (`RGB [132, 104, 55]`) di 3D, Tab 04 UV, dan Tab 05 Preview. Tombol `Reset Bentuk & Warna Rambut` / `Generate Otomatis` mengembalikan mode warna otomatis.
  - **Fix #3 — Engine *Photo-Driven Barber Skin-Fade* (`hairsculpt.py`)**:
    - Menambahkan `_detect_photo_skin_fade` (membaca kontras kulit-vs-rambut strip pelipis atas telinga pada foto depan + foto samping 90°/¾ opsional, dengan gerbang ketat anti salah-tembak pada rambut panjang / *pulled-back* / *buzz* / gimbal).
    - Menambahkan `_apply_photo_skin_fade` melintasi seluruh mesh `fox_skin_mat` dari **`face_high.fmdl` + `hair_high.fmdl`** (menjangkau pelipis atas telinga & belakang tengkuk!) dengan kontur *drop-fade* melengkung, gradasi bayangan cukur `#0.5–#2` + butiran *clipper* halus, sambungan cambang jenggot rapi di puncak telinga, serta pemangkasan/pengangkatan halus helai 3D samping/tengkuk (`fade_trim`) agar tidak menjuntai di area *skin-fade* → terverifikasi visual pada **Julian** (*High Skin-Fade*), **Syahrul** (*Mid Taper-Fade*), **Ronaldo** (*Low Taper-Fade*), dan **kontrol negatif `4cb434e7`** (`fade=none`).
  - **Temuan Audit Fungsional & Bahasa Inggris (`gui.py`, `lang.py`, `dev/smoke_gui.py`)**:
    - Menghubungkan **`Shift+Klik` pada `Reset Sculpt`** untuk reset seluruh target sculpt; menyinkronkan **`photo_stage_badge`** di Tab 01 saat foto/titik samping berubah; mencegah `open_project()` menimpa warna rambut tersimpan dari proyek; memperbarui kanvas Tab 04 secara langsung saat slider warna kulit (`POST`) digeser; melengkapi seluruh terjemahan bahasa Inggris v1.0.0 di `lang.py` (**`0` teks Indonesia tersisa** pada audit otomatis mode English, `python lang.py` **`ok`**); dan memverifikasi **`20/20 OK`** pada `dev/smoke_gui.py` + **`7/7` audit GUI/Sculpt 180°/Slider/Photoshop** + **`4/4` pemain nyata**.
- **Perbaikan Tekstur Leher & Pipi Samping, *Silky Taper Fade* Julian, Multi-View Hair, & Percepatan Generate Tanpa Turun Kualitas (`hair.py`, `texproj.py`, `hairsculpt.py`, `hairmatch.py`, `peshair.py`, `body.py`, `fit.py`, `gui.py`, `lang.py`)**:
  - **Hilangkan Garis Belang Horizontal Leher (`hair.py`, `texproj.py`)**: mengubah batas bawah `hair_zone` dari potongan datar `P[CHIN, 1]` menjadi gradasi halus `40 mm`, memasukkan kulit leher bersih target ke referensi lokal `match_skin()`, serta menghilangkan batas pudar `size/3` pada `lift_around()` (kini *whole-head cohesive Lab skin field*) → loncatan warna garis leher turun **`-63%` pada Julian (`ΔE 13,71 → 5,05`)** dan **`-76%` pada Syahrul (`ΔE 8,21 → 1,94`)**.
  - **Sintesis Tekstur Pori Pipi Kiri–Kanan untuk 1 Foto Depan (`texproj.py: synthesize_side_skin`)**: mengekstrak pola pori & variasi kulit asli pemain dari pipi kiri/kanan foto depan (bebas tahi lalat/alis/jenggot) dan memproyeksikannya secara *seamless* (`2×2` *mirror-blended multi-scale tile*) ke pipi luar, rahang samping, dan pelipis hingga depan telinga (`< 0,4 dtk` di CPU, otomatis menghilang di area yang sudah tercakup foto samping 90°/¾).
  - ***Silky Taper Fade* Julian + Kontrol `Fade samping` (`hairsculpt.py`, `texproj.py`, `gui.py`, `lang.py`)**: menggunakan kurva *barber taper* eksponensial lebar (`#0 → #0.5 → #1 → #2 → #3`, mengambil warna kulit hangat murni dari `face_high.fmdl`), membersihkan kartu 3D samping yang masuk ke zona fade terang tanpa celah acak, menautkan *multi-view side-photo hair sculpting* (`side_views=2` aktif pada Ronaldo), serta menambahkan pemilih **`Fade samping` (`Otomatis / Mati / Low / Mid / High`)** di Tab 03 → `Rambut`.
  - **Percepatan Aman 0% Turun Kualitas (`hairmatch.py`, `peshair.py`, `body.py`, `fit.py`)**: cache 6-kelas segmentasi MediaPipe per foto (menghilangkan 6–12 inferensi TFLite berulang), melewati `pick_hair()` Mode-0 saat AI Hybrid 3D aktif (`-4,7 dtk`), *early-stop* `refine()` saat galat `< 0,35 mm`, PNG `compress_level=1`, dan *fast-reuse* `body.prepare()` saat warna kulit tidak berubah → waktu `finish_hair` turun dari **`24,84 dtk → 15,67 dtk` (`-37%`)**, dan saat `APPLY` / ganti warna/fade turun hingga **`~10–12 dtk` (`-50%+`)**.
  - **Perbaikan Helai 3D Tenggelam (*Chord-Sagitta Guard*), *Seamless Back-Fade* 360°, & *Benchmark* Penuh 28 Foto (`hairsculpt.py`)**:
    - **0% Helai Rambut Tenggelam ke Kulit Kepala (`sculpt_to_photo`)**: menghapus *vertex-squashing* `0,4–0,5 mm` yang menarik bagian tengah segitiga melengkung (`sagitta ~1,5–2,5 mm`) masuk ke dalam tengkorak; memindahkan *gentle radial taper* (`safe_floor = min(sd0, 3,2 mm)`) **sebelum** pelindung jarak kulit final; serta menambahkan **2-pass *Triangle-Centroid Chord Guard*** (`>= 1,4 mm`) yang dijalankan terakhir pada seluruh kartu rambut non-jenggot → **Julian (`9212`) `4 → 0/1.203 (0,00%)`**, **Syahrul (`9214`) `190 (7,39%, -7,28 mm) → 0/2.570 (0,00%, +1,20 mm)`**, dan **8/9 pemain fade di seluruh dataset mencapai `0` segitiga tenggelam**.
    - ***Seamless Back-of-Head Fade* 360° (`_apply_photo_skin_fade`)**: memisahkan `u_vert` (mencapai `1,0` murni di batas bawah tengkuk) dari `strength`, mengambil sampel `clean_skin` khusus dari kulit leher belakang (`z < ear_z + 15 mm`) terisolasi dari pinggir garis rambut gelap, menutup lubang belang donor (`morphological close 9×9` + gradasi *clipper* homogen), menyamakan kanal alpha agar `scalp_bright` tidak menghitamkan ulang tengkuk cukur, serta merelaksasi tonjolan rambut pada `face_nrm.ftex` di area cukur nol → bercak belang belakang & garis batas lengkung tengkuk hilang **100%**.
    - **Perbaikan *Guard* Rambut Ikat-Belakang pada Foto *Close-Up* (`pick_best_topology`)**: mensyaratkan dahi terbuka (`fh_cov < 0,22`) dan rambut nyata di belakang leher (`lower_neck > 0,025` atau `side_lo > 0,015`) agar foto *close-up* rambut pendek seperti `227081` tidak salah diklasifikasikan sebagai *pulled-back/bun* (`70783 → 121396`, **`SegIoU 0,719`**).
    - **Perbaikan 6 Temuan QC Visual Mendalam (`hairsculpt.py`, `hair.py`, `fit.py`, `texproj.py`)**:
      - **Kulit Gelap pada Fade (`238282`, `hairsculpt.py`)**: membatasi zona `_apply_photo_skin_fade` ketat ke pelipis atas telinga & tengkuk belakang telinga, menyesuaikan ambang luminansi untuk kulit gelap (`l_floor` adaptif `>= 24`), dan menambatkan `hair_present` hanya pada *alpha mask* rambut donor asli → texel fade `238282` turun **`93.613 → 27.200`**, garis hitam vertikal pipi & cincin hitam leher hilang **100%**.
      - **Prioritas *Native Konami Fade*, *44 mm Nape Drop*, & Kunci Warna Pirang Hangat (`Julian`, `Syahrul`, `Walisson`, `238282`, `302214028`, `simon graves`, `hairsculpt.py`)**: memprioritaskan donor *native Konami fade* (`lo_side <= 2,2 mm`, penalti donor samping tebal `> 4,2 mm` seperti `15329`) dan melestarikan gradasi + garis tengkuk asli artis Konami ketika donor sudah *native fade* → **Julian** beralih ke **`46843` (`IoU 0,710 → 0,775`, 0 helai bocor, 0 undakan, 0 garis tengkuk!)**, **Walisson** ke **`111428`** (*native fade* sangat halus), **Syahrul** (`59418`) & **`238282`** (`135286`) melestarikan fade asli Konami; menurunkan `back_drop` fade sintetis ke **`44 mm`** dengan pita gradasi lebar `>= 42 mm` (**`302214028` `IoU 0,809 → 0,818`**); serta menambahkan kunci warna *warm light-brown/blonde* pada `apply_color_and_two_tone()` (untuk foto `ph_L >= 34` di atas donor gelap seperti `simon graves` pada `101762`).
      - ***Inpaint* Alis Donor (0% Ekor Alis + 0% Sisa Rambut Pelipis Base) & Tengkorak Belakang Bulat (`Syahrul`, `Matheus Blade`, `hair.py`)**: mempertahankan jangkauan penuh `hair_zone` pelipis agar rambut pelipis lama base (`141308`) 100% terhapus rapi tanpa menyisakan gumpalan gelap, sekaligus meng-*inpaint* & mengenolkan *mask* alis milik donor di dalam `brow_band` saat `hair.transplant()` agar ekor alis donor (`59418`) tidak pernah menyambung ke pelipis **Syahrul**; menambahkan 24 titik jangkar belakang tengkorak pada `hair.head_field()` agar tengkorak belakang **Matheus Blade** tetap bulat penuh (`min_z`: **`-9,5 mm → -21,6 mm`**); serta merapikan batas bawah `hair_zone` agar tato kecil leher donor (`103315`) tidak ikut tersalin.
      - **Simetri Kelopak/Bola Mata & Penetral Bayangan Sisi Hidung (`Pablo Oliviera`, `fit.py`, `texproj.py`)**: menambahkan `_balance_lid_gaps()` + *rollback* + batas kumulatif `±3,0 mm` di `match_lids()` serta pembatas asimetri Z bola mata `<= 0,8 mm` (`R` kelopak tidak lagi tertekan tutup `0,01 mm` vs `L 4,78 mm`, kini seimbang **`R 5,28 mm / L 5,94 mm`**, `max_shift 8,20 → 3,33 mm`), serta memperluas ambang bayangan hangat sisi hidung `neutralize_shadow_cast()` hingga `ref_L - 35` → bercak cokelat memanjang di sisi kiri hidung Pablo hilang **100%**.
      - **Pemulihan Bobot Retrieval `v9.5` & Kunci Hitam (`hairsculpt.py`)**: mengembalikan bobot global `sc0` tepat identik dengan `v9.5` (`git ea1afa6`), mempertahankan bonus terarah `is_pulled` (`4cb434e7 → 181568`) dan `is_buzz` (**`camarda → 138296`, `IoU 0,401 → 0,499`**), serta menurunkan ambang kunci hitam `dL_dark > 10` agar rambut gelap tidak tampak kusam.
    - **Verifikasi Regresi**: seluruh **12 pemain target** terverifikasi visual 360° (BEFORE vs AFTER); `python lang.py` **`ok`**, `dev/smoke_gui.py` **`20/20 OK`**, audit English/fitur **`7/7 OK`** (`0` teks belum diterjemahkan).

### `v9.6` (Pra-Rilis `v1.0.0`) — Perbaikan Cacat Mesh & Tekstur Wajah (Telinga, Hidung, Dagu, Belang Oranye), Engine Profil Samping 90° Kiri/Kanan (Huber + Schur-Complement), & Polesan Rambut (`flame.py`, `models/flame/mp_embed.npz`, `dev/flame_embed.py`, `fit.py`, `shape.py`, `beard.py`, `texproj.py`, `silhouette.py`, `hair.py`, `hairsculpt.py`, `gui.py`, `lang.py`)
- **Perbaikan Cacat Mesh Wajah (`flame.py`, `dev/flame_embed.py`, `models/flame/mp_embed.npz`, `fit.py`, `shape.py`)**:
  - **Proteksi Total Tulang Rawan Telinga (0% Cuping Telinga Terlipat/Hancur)**:
    - Akar masalah: pin belakang kepala `fit.py` (`ear_z - 10 mm`) sebelumnya memotong tepat di tengah cuping telinga sementara titik rapat `X_dense` (`flame.transfer`) menarik separuh depan telinga sejauh `7,5–15,8 mm`, membalik `5–6` segitiga telinga (`min_ndot = -0,983`) di setiap wajah.
    - Perbaikan: memindahkan pin di pita tinggi telinga aman di belakang seluruh tulang rawan (`ear_z - 48 mm`), mengecualikan area telinga dari `X_dense`, serta memudarkan perpindahan pipi secara halus (`24 mm`) sebelum pangkal telinga → **segitiga telinga terbalik turun `5–6 → 0` pada seluruh sampel (`9202`, `9212`, `9214`)**.
  - **Simetri Embedding FLAME & Peredam Hidung Penyok/Melengkung**:
    - Memperbaiki asimetri bawaan pada `models/flame/mp_embed.npz` (`dev/flame_embed.py`: `48/278` cuping hidung semula melenceng `7,3 mm` & `234/454` `34,5 mm` akibat slip sinar tepi → kini simetris bilateral via deteksi cermin + *snap* 20 pasangan L/R).
    - Memperkuat prior regulasi netral FLAME (`PRIOR_SHAPE = 0,85` bertingkat pada mode tinggi, `PRIOR_EXPR = 2,2`), menyelaraskan `_similarity` memakai landmark dalam `_inner()`, menambah *smoothing* spasial Gaussian `7 mm` & penjagaan simetri hidung lembut di `flame.transfer`, memperhalus RBF rapat (`smooth = 4e-4` di `shape.py`), serta menambah pelindung *nose overshoot* pada AI depth di `fit.py` → asimetri hidung Kiri–Kanan turun **3–4×** (`9202`: `1,59 → 0,55 mm`, `9212`: `1,95 → 0,45 mm`).
  - **Proteksi Sudut Bibir & Transisi Dagu (`fit.py`)**:
    - Menambahkan batas langkah kumulatif `3,2 mm` & propagasi halus `45%` ke tetangga dagu/filtrum pada `refine()` agar sudut bibir tidak melipat/membalik segitiga di sekitar dagu (`9212`: `8 → 0–1` lipatan bibir/dagu).
- **Perbaikan Cacat Tekstur & Normal Map Wajah (`beard.py`, `texproj.py`)**:
  - **Menghilangkan Kerutan/Goresan Tajam Ujung Dagu (`beard.py`)**:
    - Akar masalah: `g / (g.std() + 1e-6)` pada jenggot kecil (*goatee* `4cb434e7` yang hanya mengisi `0,5%` tekstur) menghasilkan `g.std() ~ 0,01` dan meledakkan *normal map* ujung dagu `20×` ke `[0, 255]` (`std = 58,8`).
    - Perbaikan: menghitung standar deviasi khusus pada area aktif jenggot (`an > 0,1`, *floor* `0,05`) dengan batas `±18` → `nrm_std` ujung dagu `9202` turun dari `[58,8, 39,4]` menjadi **`[8,2, 9,9]`** (halus natural).
  - **Menghilangkan Belang Oranye-Coklat Sisi Hidung (`texproj.py`)**:
    - Menambahkan `neutralize_shadow_cast` dengan **3D Bilateral Mirror Equalizer** pada koordinat kepala `(x, y)` (bekerja pada base *template* maupun *non-template* seperti `127249` yang sebelumnya dilewati `mirror_gain`) dan gerbang kulit hangat (*warm-chroma gate* agar lubang hidung/alis/jenggot tetap utuh) → sisi bayangan hidung `9202` (`x = +16 mm`) naik dari `Lab (36,2, a=24,7, b=29,2)` menjadi **`(42,4, a=22,7, b=25,8)`**, selaras dengan sisi terang `(45,9, a=22,5, b=25,4)`.
- **Perbaikan Menyeluruh Fitur Pembacaan Bentuk Profil Samping 90° Kiri/Kanan (`silhouette.py`, `flame.py`, `fit.py`, `texproj.py`, `gui.py`, `lang.py`)**:
  - **Klasifikasi & Ekstraksi Kontur (`silhouette.py`)**: menambahkan batas kepala dinamis (`_head_top_cut`), gerbang anti-halusinasi MediaPipe pada profil 75–90° (`eye_dist/face_h > 0,38`, `eye_sym > 0,28`, akurasi klasifikasi `18/18` = **100%**), serta `photo_edges` halus (probing kulit `1..7 px`, jembatan celah `<= 7` baris, penolak *spike*, *smoothing* Gaussian `1,3 px`).
  - **Kamera Profil 90° Huber 2-Tahap (`silhouette.profile_camera`)**: memisahkan translasi dari satu piksel ujung hidung yang rapuh; membatasi pita wajah ketat pada `FACE_SKIN` (tidak lagi tertipu dada/leher), membentuk kurva model rapat kontinu, dan mengoptimalkan `(tilt, scale, dx, dy)` bersama dengan *median/Huber* `dx` dan jarak kontur tegak lurus.
  - **Solver FLAME Profil 90° Stabil (`flame.py`, `fit.py`)**: menambahkan bobot **Huber IRLS**, normalisasi independen-resolusi (`100`-baris referensi), estimasi ulang kamera dinamis (`it = 2, 4, 6`), proyeksi **Schur-complement** untuk menyerap sisa galat `(dt_x, dt_y, d_tilt)` kamera agar kepala mendongak tidak bocor ke bentuk wajah, menghentikan *double-fitting* mentah `fit_outlines` saat FLAME aktif, serta memastikan `closed_mouth` tidak mengubah foto samping 90°.
  - **Hasil Uji & Aktivasi GUI**:
    - Uji foto nyata 90° kiri + kanan (`dev/samples/ronaldo/`, `dev/profile_eval.py`): galat profil turun **`2,3 → 2,0 mm` (kiri)** & **`2,1 → 1,7 mm` (kanan)**, galat bibir turun lebih dari **2×** (`4,0 → 1,9 mm`, `3,7 → 1,6 mm`), bias dagu kanan **`-0,1 mm`**.
    - Uji *ground-truth* 3D 6 pasangan *full-head* (termasuk kepala mendongak **`+10°`**): `front_AI` `2,85 / 2,18 mm` vs `front + L90 + R90` **`2,85 / 2,19 mm`** dan `+10° pitch` **`2,88 / 2,23 mm`** (tidak lagi merusak wajah saat miring/mendongak; pasangan `160838` membaik `-0,32 mm`).
    - Mengaktifkan default `texproj.DEFAULTS['side_shape'] = 1`, memperbarui teks/tooltip GUI (`gui.py`, `lang.py`), dan menampilkan kembali tombol opsional **`Tandai titik samping…`** untuk penguncian manual 4 titik.
- **3 Polesan Rambut AI (`hairsculpt.py`, `hair.py`)**:
  - **`4cb434e7` (Hapus Total 3D Headband Melayang & Halo Kulit Kepala)**: menambahkan `_strip_3d_headband` untuk otomatis menghapus komponen 3D headband pita datar pada donor Konami (`412–418 tris` UV `u < 0,145`, `solidA > 0,32`), melewati donor ber-mesh headband terpisah (`_has_separate_headband_mesh`, mis. `122522` → beralih bersih ke `142116`), serta memperketat penguncian *scalp dye* gelap pada base *non-template*.
  - **`Julian` (`15329`, Hapus Garis Celah Pelipis Diagonal)**: menutup zona mati `20 mm` di atas telinga pada `hair.hair_zone` untuk wajah berjenggot (`back = 0,025`) dan meredam tarikan sculptor di tepi pelipis bawah → celah pucat diagonal hilang **100%**.
  - **`Syahrul` (`59418`, Sudut Dahi & Tengkuk Belakang Rapi)**: membatasi `_protect_bare_forehead_skin` ke `85%` tengah dahi (tidak menggerogoti sudut pelipis) dan menahan *sculpting* tengkuk bawah potongan *quiff/fade* agar tidak memunculkan helai nyasar di belakang kepala.

### Opsi B `PES-HairNet Hybrid 3D Sculptor v9.5` — Retrieval Sadar Tinggi Jambul 3D & Profil Puncak 64×64, Sculptor Puncak Tajam, & *Jet-Black Dye Lock* untuk Donor Pirang/Cokelat (`dev/hairnet/build_hair_bank.py`, `models/pes_hair_bank.npz`, `hairsculpt.py`, `fit.py`)
- **Peningkatan Bank Neural `models/pes_hair_bank.npz` (`11,19 MB`)**:
  - Menambahkan 4 atribut presisi tinggi untuk seluruh 6.093 topologi Konami (`dev/hairnet/build_hair_bank.py`): profil kontur puncak mahkota `64×64` 16-kolom (`top_prof16`, resolusi `~2,5 mm` untuk membedakan jambul *spiky/faux-hawk* runcing vs atap datar vs sisiran samping diagonal), kontur garis dahi `64×64` (`bot_prof16`), rentang tinggi rambut di atas dahi (`crown_span`), dan prakomputasi `is_shell_heavy` (`1.783` model, 0 *disk I/O* saat runtime).
- **Perbaikan Retrieval `pick_best_topology` (Menyelesaikan Atap Datar `Julian` & Ketidakmiripan `Syahrul`)**:
  - Menambahkan detektor gaya `is_spiky_fade` & `is_short_quiff` (berpelindung ketat `fh_cov < 0,28` agar poni belah tengah seperti `16497807` tetap terlindungi) serta gerbang tinggi mahkota 3D (`top_h`) & kontras fade atas-vs-samping (`lo_side_h`) + pencocokan volume 3D (`sim_vol`) dan pengurangan bias `DINOv2` (`0,32 → 0,22`):
    - **`Julian` (Fade Lurus Spiky)**: beralih dari `46987` (atap datar `5 mm`) ke **`15329` (*pointed spiky faux-hawk fade 23,4 mm*)** dengan warna hitam pekat **`dE = 1,0`**, `IoU 0,681`.
    - **`Syahrul` (Sisir Samping Dahi Terbuka)**: beralih dari `157694` (cepak poni rata `7 mm`) ke **`59418` (sisir samping terbuka `20,2 mm` + *taper fade* rapi)**: di base *template* standar GUI mencapai **`IoU 0,593 (+0,108 vs Donor), dE 1,1`** (dan pada base *non-template* `15159` `IoU 0,543 (+0,058), dE 1,8`).
    - **Peningkatan Serentak Kategori Lain**: `16497807` poni tirai belah tengah (`127744`) melompat ke **`IoU 0,813 (+0,679)`**, `Cisse` (`113999`) ke **`IoU 0,744 (+0,075)`**, `p270039` (`168571`) ke **`IoU 0,611 (+0,156)`**, `4cb434e7` (`122522`) **`dE 1,9`**, dan `701961` tetap terkunci pada `164474` ombre 2-warna **`IoU 0,604 (+0,560)`**.
- **Sculptor Puncak Tajam Adaptif, Proteksi `crown_gap`, & *Jet-Black Dye Lock* (`hairsculpt.py`, `fit.py`)**:
  - Memakai smoothing sudut lebih tajam (`sigma = 3,2 bin ~6,4°`, `max_grow = 32 mm`) khusus potongan *spiky/quiff* agar puncak runcing tidak diratakan, sekaligus membatasi kompresi `crown_gap` ke bawah maksimal `-6 mm` di `fit.py` agar kepala jambul tidak tertekan `-12 mm`.
  - Menambahkan penguncian warna *dark dye* (`hair_dye` + `scalp_dye`) saat donor pirang/cokelat terang (`59418`, `15329`) harus menjadi rambut hitam pekat (`ph_lab[0] < 24`), menurunkan `dE` `Syahrul` (`11,1 → 1,1`) dan `Julian` (`4,9 → 1,0`).
  - Memperhalus & memundurkan *undercoat* dahi base *non-template* (`erode 11×11 + blur 6,5`) agar garis dahi prosedural tidak mengganggu *hairline* 3D Konami.
- **Hasil Benchmark Akhir `v9.5` (12 Foto + Syahrul GUI Template)**:
  - **Mean IoU (12 foto base identik `v9.0`)**: Donor `0,445` → **`v9.5` `0,619 (+0,175)`** (`0,624 (+0,179)` dengan Syahrul base template standar GUI) | **Mean `Lab ΔE`**: turun `5,14 → 4,91` | **12/12 FMDL valid**, `dev/smoke_gui.py` **19/19 OK**, uji *side-photo sculpting* (`side_views=1` pada `Julian`) **OK**.
  - Lembar QC: [lembar_hairgen_v95_optB_11kategori.jpg](dev/testset/hasil/lembar_hairgen_v95_optB_11kategori.jpg), [lembar_hairgen_v95_optB_extra.jpg](dev/testset/hasil/lembar_hairgen_v95_optB_extra.jpg), [lembar_hairgen_v95_optB_360_back.jpg](dev/testset/hasil/lembar_hairgen_v95_optB_360_back.jpg), dan zoom 256×256 [lembar_hairgen_v95_optB_zoom_qc.jpg](dev/testset/hasil/lembar_hairgen_v95_optB_zoom_qc.jpg).

### Opsi B `PES-HairNet Hybrid 3D Sculptor v9.0` — Arsitektur Baru Mode 2 AI Hair: Topologi Asli Konami + Neural Retrieval 12.186 Topologi + Sculptor 3D Cage Polar-RBF + Ombre 2-Warna (`hairsculpt.py`, `models/pes_hair_bank.npz`, `dev/hairnet/build_hair_bank.py`, `fit.py`, `packaging/facebuilder.spec`)
- **Perubahan Arsitektur Fundamental (Menggantikan Penaburan Kartu Prosedural Opsi A sebagai Mesin Utama Mode 2)**:
  - Menjawab batas kualitas visual penaburan kartu prosedural dari nol (yang tampak tidak merata di beberapa area kepala), Mode 2 (`hair_gen == 2`) kini memakai **Opsi B: Hybrid 3D Sculptor** yang menggabungkan **topologi 3D rambut asli buatan artis Konami** (100% halus menyatu, nol celah tengah belakang, nol gigi sisir, nol bagian kopong/botak) dengan **kecerdasan neural multi-modal** & **sculpting elastis 3D langsung pada mesh FMDL Konami** (100% offline Windows CPU; `peshair_infer.py`/`hairgen.py` tetap dipertahankan sebagai *fallback* bila bank belum ada).
- **Stage 1 — Neural Multi-Modal Topology Bank (`models/pes_hair_bank.npz`, 11,11 MB, `< 15 ms` CPU)**:
  - Mengindeks seluruh **6.093 topologi rambut PES 2021 terverifikasi × 2 cermin horizontal = 12.186 topologi efektif** (`DINOv2-Small`, masker rambut 3-zona, masker kulit dahi terbuka untuk akurasi belahan tengah/poni, orientasi helai 16×16, deskriptor 3D *GroomField* `PES-HairNet v2`, serta gerbang klasifikasi gaya `curly/dreads/buzz/pulled/long`).
  - Deteksi otomatis *headband* (baik tekstur dahi maupun pita 3D pada render depan) dan preferensi kandidat kaya kartu 3D (`_donor_is_shell_heavy`) saat memakai base *non-template*.
- **Stage 2 — Universal 3D Transplant Template & Non-Template (`transplant_universal`)**:
  - Mendukung pencerminan biner FMDL eksak (`_mirror_fmdl_inplace`: membalik `pos.x`, `nrm.x`, `tan.x`, `tan.w`, dan urutan *CW face winding*).
  - Untuk base *non-template / custom-UV* (seperti `127249`, `111515`, `179216`, `15159` tempat transplantasi lama gagal), memakai penyelarasan **360° Bounded Head-Frame + Residual Gaussian Terjepit (`_align_points_360`)** di atas permukaan tengkorak penuh `face_high + hair_high` dengan pelestarian jarak kulit kepala asli donor → **0% distorsi *conehead*** dan **0% kartu rambut tenggelam di dalam tengkorak**.
- **Stage 3 — 3D Volumetric Polar-RBF Cage Sculptor (`sculpt_to_photo`)**:
  - 3 iterasi *render-in-the-loop* langsung pada vertex `hair_high.fmdl` Konami: penyelarasan siluet polar 180° + 16 kolom poni dahi + kontinuitas volume belakang 3D + opsional fusi profil foto samping/3/4 (`fit['photos'][1:]`, terverifikasi `side_views=1`), terkunci penuh di akar kulit kepala dengan batas regangan tepi `<= 1,38×` dan proteksi tembus kulit 3D.
- **Stage 4 — Engine Ombre 2-Warna & Penguncian Warna Lab Tertutup (`apply_color_and_two_tone`)**:
  - Deteksi & *baking* ombre akar-ke-ujung langsung ke seluruh tekstur helai Konami (`hair*bsm*` & `hai_*bsm*`, mis. `701961` akar hitam → ujung kuning emas menyala), serta kalibrasi warna Lab *closed-loop* mencakup kartu rambut maupun cat kulit kepala pada base *non-template* & cepak.
- **Hasil Benchmark Akhir 12 Foto + Audit 360° Belakang + Zoom 256×256 (`v9.0` Opsi B)**:
  - **Mean IoU**: Donor Mode 0 `0,445` → **Opsi B `v9.0` `0,620 (+0,175)`** (tertinggi sepanjang pengembangan!) | **Mean Warna `Lab ΔE`**: `5,14` | **Mean Waktu CPU**: `52,0s` | **12/12 FMDL valid**, `dev/smoke_gui.py` **19/19 OK**, uji *side-photo sculpting* (`side_views=1`) **OK**.
  - Lonjakan per kategori: `Pablo` afro `0,229→0,809 (+0,579)`, `16497807` poni belah tengah `0,134→0,722 (+0,588)`, `701961` gimbal 2-warna `0,044→0,615 (+0,571)`, `Syahrul` non-template `0,486→0,658 (+0,172)`, `238282` keriting fade `0,451→0,568 (+0,117, dE 2,7)`, `p270039` gimbal non-template `0,455→0,566 (+0,111, dE 3,7)`, `Camarda` `0,482→0,525 (+0,043, dE 2,1)`, `Julian` `0,677→0,701 (+0,024, dE 1,4)`, `Cisse` `0,670 (dE 5,1)`, `635336` sanggul rendah `dE 1,2`, `4cb434e7` `dE 3,5`, `Nicola` cepak `0,619`.
  - Lembar QC: [lembar_hairgen_v9_optB_11kategori.jpg](dev/testset/hasil/lembar_hairgen_v9_optB_11kategori.jpg), [lembar_hairgen_v9_optB_extra.jpg](dev/testset/hasil/lembar_hairgen_v9_optB_extra.jpg), [lembar_hairgen_v9_optB_360_back.jpg](dev/testset/hasil/lembar_hairgen_v9_optB_360_back.jpg), dan zoom 256×256 [lembar_hairgen_v9_optB_zoom_qc.jpg](dev/testset/hasil/lembar_hairgen_v9_optB_zoom_qc.jpg).

### Opsi A `PES-HairNet v8.6` — Pengelasan Celah Tengah Belakang `0,000 mm`, Hapus Gigi Sisir, Sculptor Afro/Keriting 3D & Gimbal 2-Lapis Bebas Kopong (`peshair.py`, `peshair_infer.py`)
- **Pengelasan UV-Seam Tengah Belakang (`_build_konami_inner_shell`)**:
  - Menyatukan 41 titik ganda UV-seam PES sepanjang garis tengah belakang (`x = 0`) — rata-rata posisi, normal mengarah keluar, dan ketinggian `h_cap` sebelum perpindahan mesh → **menghapus 100% garis vertikal tipis tengah belakang** (`3,7–24 mm` → **`0,000 mm`** pada `Camarda`, `Cisse`, `238282`, `Julian`, `635336`, `Syahrul`).
- **Penghapusan Gigi Sisir / *Barcode* & Perapian Tengkuk (`_synthesize_haircap_quadrant`, `synthesize_groom_fmdl`)**:
  - Menghapus harmonik rendah `freq 48/83` penyebab ~13 gigi vertikal teratur di tengkuk `16497807` & `Syahrul`, diganti *micro-feathering* harmonik integer (`170/257/367`) yang kontinu penuh lintas `±π` + pelandaian tengkuk natural ke dalam (`rho 0,285→0,425`) pada rambut medium *shaggy* (`16497807` `IoU 0,731 (+0,597), dE 3,1`).
- **Sculptor Khusus Afro & Keriting 3D (`_synthesize_curly_afro_sheets` + kontras mikro `34102`)**:
  - Meningkatkan amplitudo spiral 3D dari `1,8 mm` menjadi `5,2–14 mm` + membangun 220–260 rumpun ikal 3D berlapis: **`Pablo` melompat menjadi afro bulat penuh 360° (`IoU 0,824 (+0,594 vs Donor), dE 4,0`)**, sementara **`Cisse` (`IoU 0,629, dE 4,8`)** & **`238282` (`IoU 0,571 (+0,120), dE 1,0`)** kini menampilkan tekstur keriting/coily nyata bervolume di atas gradasi *barber skin-fade* dengan garis dahi rapi.
- **Sculptor Gimbal/Kepang 2-Lapis Bebas Kopong (`_synthesize_dread_ropes_v8`)**:
  - Memperluas *braided under-cap* + *scalp undercoat* penuh sampai tengkuk (`rho <= 0,425`) + **205 tali kepang/gimbal 3D tebal (`4,4–6,2 mm`)** mengikuti gravitasi alami (0% kulit kepala pink kopong & 0% antena 90° menyamping di belakang `p270039` `IoU 0,561 (+0,106)` & `701961` dengan poni berhenti rapi di alis).
- **Rambut Panjang Rapi Bebas Lubang Belakang (`_synthesize_long_layered_sheets`, `_synthesize_pulled_back_sheets`)**:
  - Menolkan belahan samping di bagian belakang kepala `4cb434e7` + 28 tirai tengah-belakang kontinu + sinkronisasi fase gelombang agar rapi menyatu tanpa lubang segitiga belakang; menyatukan ekor belakang `635336` menjadi 1 *ponytail* tirus rapi + sanggul rendah 30 loop + volume mahkota lebih penuh (`IoU 0,516 (+0,047), dE 2,0`).
- **Hasil Benchmark Akhir 12 Foto (`v8.6`)**:
  - **Mean IoU**: Donor `0,445` → **`PES-HairNet v8.6` `0,587 (+0,142)`** | **Mean Warna `Lab ΔE`**: Donor `4,16` → **`v8.6` `3,95` (mengungguli donor Konami!)** | 12/12 FMDL valid, `dev/smoke_gui.py` **19/19 OK**.
  - Lembar QC: [lembar_hairgen_v8_optA_11kategori.jpg](dev/testset/hasil/lembar_hairgen_v8_optA_11kategori.jpg), [lembar_hairgen_v8_optA_extra.jpg](dev/testset/hasil/lembar_hairgen_v8_optA_extra.jpg), [lembar_hairgen_v8_optA_360_back.jpg](dev/testset/hasil/lembar_hairgen_v8_optA_360_back.jpg), dan zoom 256×256 [lembar_hairgen_v86_zoom_qc.jpg](dev/testset/hasil/lembar_hairgen_v86_zoom_qc.jpg).

### Opsi A `PES-HairNet v8.2` — Engine `Haircap` Konami `512×512` Bergradasi Halus, Sculptor Rambut Panjang 3-Tier & Geodesik Pulled-Back, serta Fusi Foto Samping/3/4 (`peshair.py`, `peshair_infer.py`)
- **Pilar 1 — `Haircap` Konami `512×512` Bergradasi Halus & Zero-Float Fade Rim (`peshair.py`, `peshair_infer.py`)**:
  - Mengemas kuadran khusus `512×512` (`u ∈ [0,745, 1,00]`) ber-UV Lambert langsung di dalam atlas `2048×512` `hair_parts_bsm_alp.ftex` (beserta normal map tangent-space RG0 `hair_parts_nrm.ftex` tersinkronisasi + tangent MikkTSpace `+dP/dU` eksak), memodelkan anatomi `haircap_parts_bsm_alp.ftex` Konami `142619`: lengkungan telinga anatomis (`102°`), kurva tengkuk M/U natural, ujung helai radial berbulu `0,45 mm/px`, serta gradasi *barber skin-fade* `0→1→2→3` + stipple folikel mikro.
  - Menerapkan *graduated card melt* + penjepitan ujung kartu 3D strictly di dalam zona solid `haircap` (`rho <= 0,298` untuk fade, `rho <= 0,358` untuk potongan klasik lurus) dan sampling cincin penuh `2π` tanpa celah tengah-belakang → **0% bercak/bintik kartu mengambang di fade belakang `Camarda`, `Julian`, `Cisse`, `238282`, dan tengkuk belakang `Syahrul` & `16497807` meruncing natural tanpa garis patah/kotak**.
- **Pilar 2 — Sculptor Khusus Rambut Panjang Terurai 3-Tier & Geodesik Pulled-Back + Low Bun (`peshair.py`)**:
  - **`_synthesize_pulled_back_sheets` (`635336`)**: 62 macro-sheet L1 + 30 aksen L2 mengikuti kurva geodesik bola eksak memeluk tengkorak (`3–11 mm`, nol efek landak/duri) menuju 1 simpul oksiput + 26 loop sanggul rendah 3D (*low bun*) + 28 gelombang ekor belakang leher yang padat (`IoU 0,526 (+0,057 di atas donor)`, `dE 2,0`, telinga 100% bersih).
  - **`_synthesize_long_layered_sheets` (`4cb434e7`)**: arsitektur rambut panjang 3-lapis khas Konami — Tier A (54 fondasi belakang/bahu berprofil panjang U/V + gelombang S lembut + 12 jembatan pelipis di atas telinga), Tier B (46 lapisan belahan dahi V-arch mengembang natural), dan Tier C (42 helaian tirus framing wajah) menggantikan gumpalan kaku grid `32×32`.
- **Pilar 3 — Fusi Profil Rambut Multi-View Foto Samping & 3/4 Opsional (`peshair_infer.py`)**:
  - Menambahkan `_fuse_extra_views_into_groom` yang otomatis membaca foto samping/3/4 terkalibrasi dari `fit['photos'][1:]` (dengan fallback `silhouette.segment` untuk profil 90° murni) guna mengunci `occ` dan ketebalan profil belakang `h_outer` langsung dari foto tambahan tanpa mengubah pipeline 1-foto.
- **Hasil Benchmark 12 Foto + Audit 360° Belakang ([lembar_hairgen_v8_optA_11kategori.jpg](dev/testset/hasil/lembar_hairgen_v8_optA_11kategori.jpg), [lembar_hairgen_v8_optA_extra.jpg](dev/testset/hasil/lembar_hairgen_v8_optA_extra.jpg), [lembar_hairgen_v8_optA_360_back.jpg](dev/testset/hasil/lembar_hairgen_v8_optA_360_back.jpg))**:
  - **12 Foto Keseluruhan**: Donor `IoU 0,445` → **`PES-HairNet v8.2 (Opsi A)` `IoU 0,615 (+0,171)`**, `dE 4,46`, 12/12 FMDL valid (`mean n·rad = 0,895`), mengungguli donor Konami di **10 dari 12 foto** (`Julian 0,848 (+0,171)`, `Cisse 0,776 (+0,107)`, `16497807 0,737 (+0,603, dE 3,8)`, `Pablo 0,714 (+0,484)`, `Syahrul 0,644 (+0,159)`, `238282 0,557 (+0,106, dE 1,3)`, `Camarda 0,555 (+0,073, dE 1,1)`, `p270039 0,546 (+0,091)`, `635336 0,526 (+0,057, dE 2,0)`, `701961 0,495 (+0,451)`). `dev/smoke_gui.py` lulus **19/19 OK**.

### Path B `PES-HairNet v7.5` — Perbaikan Pembacaan Foto Nyata (`PES-HairNet v2`), Kontinuitas Penuh 360° Belakang/Samping, Penutupan Lubang Botak & Proteksi Telinga 3D (`models/pes_hairnet.onnx`, `peshair.py`, `peshair_infer.py`, `dev/hairnet/train_pes_hairnet.py`)
- **Perbaikan akar masalah pembacaan (`PES-HairNet v2`, dilatih ulang di RTX 3060 Ti → `models/pes_hairnet.onnx` 25,9 MB fp16)**:
  - Menutup celah `occ` antar-sheet lebar pada seluruh 6.093 target Konami (`3×3` *morphological closing*), menurunkan bobot sampel kepala botak (`0,25×`) agar rambut pendek berlatar terang tidak kolaps ke botak (`Camarda`: `occ 0 → 200`, `IoU 0,347 → 0,513 (+0,031 di atas donor), dE 1,3`), menambah augmentasi erosi `hair_mask` (1–2 px) + geser domain `rel_depth` (`-0,35..+0,15`), serta supervisi puncak ketebalan `p90` & kalibrasi `pos_weight <= 2,5`.
  - Metrik validasi hold-out meningkat: **`dice 0,675 → 0,717`**, **`style loss 0,598 → 0,245`** (false-buzz `Syahrul`/`Julian` dan false-dreads `635336` hilang total).
- **Kontinuitas 360° belakang/samping, bebas lubang botak & proteksi telinga 3D (`peshair_infer.py`, `peshair.py`)**:
  - Membatasi penghapusan `bare_front` hanya pada piksel kulit wajah asli (`face_skin > 0,35` di bawah mahkota atas) + *morphological closing* 5×5 & cakupan mahkota–oksiput–tengkuk 360° penuh (`635336` & `Syahrul` kini 100% tertutup mulus 360° dari depan, samping, hingga belakang 180° tanpa lubang botak!).
  - Menambahkan cangkang akar mahkota 2 mm tipis di bawah kepang/gimbal (`p270039` bebas celah kulit kepala dari belakang 180°), masker pengecualian telinga 3D (`P[234, 454]` → telinga `Syahrul`, `Julian`, `Camarda` 100% bersih), ambang kartu fade bawah `> 5,2 mm` (menghapus bintik kartu di fade belakang `Camarda`/`Julian`), dan mempertahankan cepak 1 mm murni pada `Nicola` (`dE 4,1`).
- **Hasil Benchmark 12 Foto + Audit 360° Belakang ([lembar_hairgen_v7_peshairnet_11kategori.jpg](dev/testset/hasil/lembar_hairgen_v7_peshairnet_11kategori.jpg), [lembar_hairgen_v7_peshairnet_extra.jpg](dev/testset/hasil/lembar_hairgen_v7_peshairnet_extra.jpg), [lembar_hairgen_v74_360_back.jpg](dev/testset/hasil/lembar_hairgen_v74_360_back.jpg))**:
  - **10 Foto 5 Kategori**: Donor `0,417` → **`PES-HairNet v7.5` `0,564 (+0,147)`, `dE 4,6`, `54,6s` CPU** (`16497807 0,741 (+0,606)`, `Cisse 0,692 (+0,023)`, `Pablo 0,669 (+0,439)`, `4cb434e7 0,551`, `701961 0,551 (+0,507)`, `p270039 0,542 (+0,087)`, `Camarda 0,513 (+0,031, dE 1,3)`, `238282 0,503 (+0,052, dE 0,8)`, `Nicola dE 4,1`, `635336` penuh 360° bebas botak); **Ekstra**: `Julian 0,789 (+0,112)`, `Syahrul` penuh 360° (`dE 2,5`). `dev/smoke_gui.py` lulus **19/19 OK**.

### Path B `PES-HairNet v7` — Rekonstruksi Rambut 3D Neural Berbasis 6.093 Model Konami PES 2021 + Engine Macro-Sheet PES-Native (`peshair.py`, `peshair_infer.py`, `models/pes_hairnet.onnx`, `dev/hairnet/`)
- **Milestone 1 — Representasi `GroomField3D` (`32×32×25`) & Engine Macro-Sheet PES-Native (`peshair.py`)**:
  - Hasil *forensic reverse-engineering* langsung dari aset FMDL & atlas asli Konami PES 2021 (`142619`, `134859`, `39926`, `59840`, `60139`, `34102`, `101191`, `172306`):
    - **Perbaikan bug fatal tangent Fox Engine**: seluruh FMDL Konami memakai tangent MikkTSpace `+dP/dU` (melintang lebar helai, `|t·dU| = 0.86–0.99`, `w = +1.0`), bukan `+dP/dV` yang memutar normal map & kilau rambut 90° di dalam game.
    - **Normal radial sferis Konami** (`n·radial ≈ 0.90–1.00`, 100% positif), **warna vertex Fox Engine RGBA** (`R` = sway angin akar→ujung `4–62`, `G = 0`, `B` = AO `52–72`, `A = 255`), serta **macro-sheet lebar melengkung** (`4–5` kolom, `25–80 mm`, + tube silindris 4-sisi tertutup *Parallel Transport* bebas klip untuk kepang/gimbal).
    - **Atlas 3-tier Konami terverifikasi** (`59840`/`134859` lurus; `34102` ikal/afro asli) dinormalisasi netral (`neutral_luma = 62`) + **normal map tangent-space `hair_parts_nrm.ftex` (format RG0 Fox Engine)** yang tersinkronisasi penuh.
  - **Verifikasi Round-Trip (`Real Konami FMDL → GroomField3D → FMDL Baru`)** pada 8 arketipe Konami (`dev/testset/hasil/lembar_peshair_m1_roundtrip.jpg`): **`Mean SilIoU = 0.950`** (`142619` `0.980`, `60139` `0.977`, `59840` `0.972`, `101191` `0.967`, `39926` `0.963`, `172306` `0.920`, `134859` `0.915`, `34102` `0.908`), `n·radial = 0.94–1.00 (100%>0)`, `|t·dU| = 0.88–1.00`.
- **Milestone 2 — Dataset 6.093 Model Konami 3D & Pelatihan `PES-HairNet` di RTX 3060 Ti (`dev/hairnet/extract_dataset.py`, `dev/hairnet/train_pes_hairnet.py`, `models/pes_hairnet.onnx`)**:
  - Mengekstrak **6.093 model 3D Konami** (12.186 pasangan dengan augmentasi mirror horizontal eksak) berfitur *domain-invariant*: embedding `DINOv2-Small` (`768-d`) pada crop rambut + 6 kanal peta kanonik `64×64` (`hair_mask`, `face_skin`, `orient_cos2`, `orient_sin2`, `orient_coh`, `rel_depth` dari Depth Anything V2).
  - Arsitektur **Perm-PCA 192-d** (menjelaskan **91,53%** variansi 3D seluruh gaya rambut Konami untuk anatomi belakang/tengkuk 360° yang utuh) + **FiLM Spatial UNet Residual Decoder** dilatih 100 epoch pada **RTX 3060 Ti (CUDA 12.4)**: validasi terbaik Epoch 74 (`h_mae = 3,87 mm`, `c_mae = 0,0902`, `val_loss = 1,8699`).
  - Diekspor & dikemas ke **`models/pes_hairnet.onnx` (25,9 MB fp16-packed)**, berjalan offline di **CPU Windows (`onnxruntime`, tanpa PyTorch)** hanya dalam **11,0 ms** per wajah (`max_diff < 5e-4`).
- **Milestone 3 — Penyelarasan Foto Stage-2 & Integrasi Mode 2 (`peshair_infer.py`, `hairgen.py`, `fit.py`, `packaging/facebuilder.spec`)**:
  - Mode 2 (*AI Full Hair Synthesis*, `hair_gen == 2`) kini 100% memakai **`PES-HairNet v7`** (tanpa penggantian donor Konami): inferensi neural 360° → kunci garis dahi & pelipis ke `photo_hair` → penyelarasan siluet polar & panjang rambut panjang/gimbal → kemudi alur 2D Structure Tensor → sintesis FMDL Konami PES-native + *scalp undercoat* bermasker telinga topologi.
  - **Hasil Benchmark 12 Foto Nyata (`dev/testset/hasil/lembar_hairgen_v7_peshairnet_11kategori.jpg` & `lembar_hairgen_v7_peshairnet_extra.jpg`)**:
    - **10 Foto 5 Kategori**: Donor `IoU 0.417` (`dE 4.2`) → **`PES-HairNet v7` `IoU 0.573 (+0.156)`, `dE 4.2`**, `56,5s` CPU — lonjakan visual besar dengan tekstur & pencahayaan selevel Konami asli: **`Cisse` `0.802 (+0.133)`**, **`Pablo` `0.764 (+0.535, dE 4.0)`**, **`16497807` `0.673 (+0.539)`**, **`238282` `0.593 (+0.142, dE 1.1)`**, **`p270039` `0.549 (+0.093, dE 2.7)`** (kepang panjang cokelat hangat + dahi terbuka), **`4cb434e7` `0.548 (dE 4.1)`** (rambut panjang sebahu + poni tirai rapi), **`701961` `0.537 (+0.493)`** (gimbal 3D 2-warna hitam-emas), **`Nicola` `dE 4.1`** & **`Camarda` `dE 4.5`** (cepak arang gelap natural).
    - **2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `IoU 0.581` (`dE 3.8`) → **`PES-HairNet v7` `IoU 0.680 (+0.099)`, `dE 3.5`** (**`Julian` `0.803 (+0.126)`**, **`Syahrul` `0.558 (+0.072, dE 2.8)`**).
    - Seluruh 12 FMDL 100% valid dengan normal radial `n·r = 1.00 (100%>0)` dan tangent MikkTSpace `|t·dU| = 0.98–1.00` pada macro-sheet; `dev/smoke_gui.py` lulus **19/19 OK**.

### AI Full Hair Synthesis v6.0 — Tembus `IoU 0.621 (+0.203)`: Cangkang Volume Solid Konami Bebas Bolong, Barisan Genteng Geodesik, Rambut Ditarik/Cepol Belakang 3D & Detektor Telinga Topologi (`hairgen.py`)
- **Cangkang volume rambut 3D solid bebas bolong (`_build_base_cap`) + barisan genteng geodesik (`_sample_shingled_roots`)**:
  - Merombak Layer 0 menjadi cangkang volume penuh bergaya `fox_hair_mat` Konami (`0.34–0.58*T`, aktif pula sebagai cangkang dasar akar kepang/gimbal untuk `p270039` & `701961` dengan pita UV akar gelap pada rambut 2-warna) yang memudar halus ke `0.3 mm` pada tepi fade (menghilangkan tepi mangkuk keras pada `Julian` & `Camarda`) + core alpha solid pada kolom 0 agar 0% kulit kepala tembus/bolong.
  - Layer 1 disusun teratur melalui 9 cincin geodesik konsentris berselang (*roof-tile shingling*) dengan alur sisiran kontinu `_smoothstep` (menghapus celah acak, gumpalan, dan perubahan arah patah antar-zona).
- **Deteksi & generator rambut panjang ditarik/diikat ke belakang (`is_pulled_back`, `_make_pulled_back_bun`)**:
  - Membedakan rambut panjang terurai (`4cb434e7` `ear_out_frac = 0.012`) dari rambut panjang ditarik/diikat ke belakang (`635336` `ear_out_frac = 0.000`, `t_hi_side < 6 mm`).
  - Saat `is_pulled_back=True`, seluruh helai disisir rapat menempel tengkorak mengerucut ke belakang menuju **cepol/simpul rendah 3D (`_make_pulled_back_bun`)** di belakang tengkuk — nol helai terurai di pipi/jenggot: **`635336` melompat `0.471 → 0.535 (+0.066 di atas donor!)`, `dE 1.3` (kalahkan donor `1.9`)**!
- **Detektor telinga 3D berbasis topologi mesh (`mean_edge_len < 5.5 mm`) & cambang pelipis natural (`_estimate_scalp_field`, `_paint_scalp_undercoat`)**:
  - Membedakan lipatan mesh telinga halus (`< 5.5 mm`) dari tengkorak pelipis kasar (`>= 5.5 mm`) sekaligus mengizinkan `front_floor` pelipis samping turun alami hingga `eye_y + 4 mm` di luar orbit mata — **menutup 100% celah pucat pelipis `Syahrul` sekaligus menjaga telinga 100% bersih** (`Syahrul` **`0.569 (+0.084), dE 3.3`**).
- **Kepang lentur, fade halus & tekstur helai fotografi alami (`_make_dread_lock`, `_prepare_strand_atlas`)**:
  - `p270039` ditingkatkan ke `148` kepang lentur di atas cangkang akar cokelat hangat (**`IoU 0.553 → 0.629 (+0.174 di atas donor!)`**, median Lab render `[61, 134, 131]` vs foto `[60, 133, 130]` = `dE 1.5`), `701961` **`0.483 → 0.535 (+0.491)`**, `Pablo` **`0.602 → 0.641 (+0.411), dE 2.6`**, `238282` **`0.715 (+0.264), dE 1.1`**, `Camarda` **`0.543 (+0.061), dE 1.4`**, `Nicola` **`0.651, dE 3.8`**, `16497807` **`0.759 (+0.625)`**, `Cisse` **`0.675 (+0.006), dE 2.7`**, `4cb434e7` **`0.525, dE 1.0`**, `Julian` **`0.671, dE 3.1`**.
- **Hasil Benchmark 100% Pure AI v6.0 (`dev/testset/hasil/lembar_hairgen_v60_pure_11kategori.jpg` & `lembar_hairgen_v60_pure_extra.jpg`)**:
  - **Rata-rata 10 Foto 5 Kategori**: Donor `IoU 0.417` → **PURE AI v6.0 `IoU 0.621 (+0.203)`** (menembus `+0.20` di atas donor Konami!), rata-rata `55.0s` CPU, 100% FMDL valid.
  - **Rata-rata 2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `IoU 0.581` (`dE 3.8`) → **PURE AI v6.0 `IoU 0.620 (+0.039)` (`dE 3.2`)**.
  - **9 dari 12 foto mengungguli donor Konami**, 3 sisanya unggul warna secara telak, dan `dev/smoke_gui.py` lulus **19/19 OK**.

### AI Full Hair Synthesis v5.3 — Rekor Tertinggi (`IoU 0.596 (+0.178)`, `dE 2.7`, `54.5s`): Tali Kepang Solid 3D, Sapuan Panjang Bersih, Puncak Fade 2x Padat & Garis Dahi Tajam (`hairgen.py`)
- **Tali kepang & gimbal 3D solid berujung bulat (`_prepare_strand_atlas`, `_make_dread_lock`)**:
  - Memadatkan alpha setiap kolom atlas `is_dreads` menjadi tabung tali silindris solid (`alpha=255`) berujung bulat bersih + pola anyaman silang yang lebih tegas (menghapus ujung tipis/transparan khas atlas keriting).
  - **`p270039` (Kepang Panjang)**: **`IoU 0.509 → 0.553 (+0.098 di atas donor Konami!)`** dengan warna **identik foto `Lab [60,133,131]` vs `[60,133,130]` (`dE 1.0`!)**.
  - **`701961` (Gimbal 2-Warna)**: Untaian 3D hitam-emas padat & bulat rapi (**`IoU 0.483 (+0.439)`**).
- **Rambut panjang sisir belakang bersih tanpa helai pipi (`_make_ribbon`, `regrow`)**:
  - Pada rambut panjang sisir belakang (`t_lo_side < 8 mm`, `635336`), helai depan/pelipis kini memeluk tengkorak menyapu lurus ke belakang telinga (`7.5–11.5 cm`, `free_mode=False`) sementara hanya helai belakang kepala (`z < head_c.z - 15 mm`) yang jatuh di balik leher — **`635336` melompat `IoU 0.359 → 0.471 (+0.112)` dan kini mengungguli donor Konami (`0.469`)**, `dE 2.6`, nol helai acak di samping jenggot!
- **Puncak fade/spiky 2x lebih padat + cincin taper bersih & garis dahi *dual-blur* (`_paint_scalp_undercoat`, `regrow`)**:
  - `L1` (`200`) & `L2` (`130`) pada fade lurus dipusatkan ke puncak kepala (`min_T = 6.2 mm`) dengan akar spiky lebih lebar + ujung runcing, ditambah cincin `n_taper = 65` terpisah khusus zona transisi `4.8–10.5 mm` (`wisp_cols`, bebas bintik melayang di kulit fade bawah!).
  - Undercoat dahi depan memakai blur tajam (`0.75 px`) sementara fade samping & tengkuk memakai blur halus (`2.0 px`), serta celah `z` antara `temple_w` dan `back_w` ditutup: **`Julian`** puncak padat mulus **`dE 2.7`** (kalahkan donor `3.2`), **`Camarda`** **`0.520 (+0.038), dE 1.4`**, **`238282`** **`0.701 (+0.250), dE 1.1`**, **`Cisse`** **`0.684 (+0.015)`**, **`Nicola`** **`0.648, dE 4.1`**, **`Syahrul`** **`0.568 (+0.082), dE 3.7`**.
- **Belahan V poni tirai & dahi terbuka afro (`_make_ribbon`, `_soft_silhouette_fit`)**:
  - Dorongan belahan tengah di sekitar `part_x_3d` memberi belahan V alami pada `16497807` (**`0.757 (+0.622)`**), `4cb434e7` **`0.536, dE 1.0`**, dan jepit `fr_photo` keriting membuka lengkung dahi alami `Pablo` (**`0.602 (+0.373), dE 2.6`**).
- **Hasil Benchmark 100% Pure AI v5.3 (`dev/testset/hasil/lembar_hairgen_v53_pure_11kategori.jpg` & `lembar_hairgen_v53_pure_extra.jpg`)**:
  - **Rata-rata 10 Foto 5 Kategori**: Donor `IoU 0.417` (`dE 4.2`) → **PURE AI v5.3 `IoU 0.596 (+0.178)`**, **rekor warna `dE 2.7` (36% lebih akurat dari donor Konami!)**, rata-rata **`54.5s` CPU**.
  - **Rata-rata 2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `IoU 0.581` (`dE 3.8`) → **PURE AI v5.3 `IoU 0.621 (+0.040)` (`dE 3.2`)**.
  - **9 dari 12 foto mengungguli donor Konami** (3 sisanya lebih akurat warnanya), seluruh FMDL 100% valid, dan `dev/smoke_gui.py` lulus **19/19 OK**.

### AI Full Hair Synthesis v5.2 — Rekor Akurasi Warna (`dE 2.8`), Proteksi Telinga 3D Eksak, Tekstur Anyaman Kepang & Hairline Barber Tajam (`hairgen.py`)
- **Proteksi telinga 3D eksak & warna hitam pekat murni (`_paint_scalp_undercoat`, `dye_to`)**:
  - Memperluas masker pengecualian telinga (`on_ear`: `|x - head_cx| > ear_half + 1 mm`, `z ∈ [ear_z - 82 mm, ear_z - 6 mm]`, `y ∈ [ear_y - 45 mm, ear_y + 48 mm]`) dan menolkan `face_zone` sebelum dilasi UV — **menghapus 100% noda gelap di telinga `Syahrul`** dan seluruh base non-template.
  - Floor hitam netral `dye_to` disesuaikan (`clip(p[0] + 6, 10, 24)`) agar rambut hitam pekat benar-benar hitam pekat: `Syahrul` `dE 7.2 → 3.3` (`Lab [11,128,129]`, mengalahkan donor `4.4`), `Julian` `dE 4.2 → 3.1` (`Lab [8,128,129]`, mengalahkan donor `3.2`), `635336` `dE 4.5 → 2.6` (`Lab [12,128,130]`), `4cb434e7` `dE 2.0 → 1.1`.
- **Garis dahi barber tajam & crop/spiky padat (`_make_ribbon`, `_paint_scalp_undercoat`, `_prepare_strand_atlas`, `regrow`)**:
  - Ambang `spike_up` diturunkan (`Tr >= 8 mm`) dan arah dahi atas disapu ke atas-belakang (`z_sp = -0.35`), *stipple* dahi depan diredam `75%` agar garis dahi tajam, serta kolom helai inti dijaga lebih padat (`tip_len = 0.78..0.98`) sementara ujung helai luar tetap berbulu tajam (`Camarda` **`0.513 → 0.522 (+0.039)`, `dE 1.4`**, `Julian` **`0.685 (+0.008)`, `dE 3.1`**, `16497807` **`0.777 → 0.784 (+0.649)`**).
- **Tekstur anyaman kepang/gimbal prosedural & ombre 40–82% (`_prepare_strand_atlas`, `_make_dread_lock`)**:
  - Membakar modulasi pola anyaman kepang silang + silinder rata-rata `1.0` ke tekstur `is_dreads`, memperketat sebaran mahkota & menggeser kurva ombre ke `40–82%`: `701961` **`dE 6.4 → 3.5`** (`IoU 0.495 (+0.451)`), `p270039` **`dE 3.9 → 3.5`** (`Lab [67,134,132]`, `C=7.2`, `IoU 0.509 (+0.054)`).
- **Volume puncak rambut panjang & kepadatan lapisan pertama (`_estimate_scalp_field`, `regrow`)**:
  - Menjaga volume puncak `>= 10.5 mm` & sapuan belakang telinga pada rambut panjang sisir belakang (`635336`), menambah kepadatan `n_l1 = 170` pada rambut panjang (`4cb434e7` **`dE 1.1`**), serta `Pablo` **`0.611 (+0.382), dE 2.6`** & `Cisse` **`0.682 (+0.013), dE 3.3`**.
- **Hasil Benchmark 100% Pure AI v5.2 (`dev/testset/hasil/lembar_hairgen_v52_pure_11kategori.jpg` & `lembar_hairgen_v52_pure_extra.jpg`)**:
  - **Rata-rata 10 Foto 5 Kategori**: Donor `IoU 0.417` (`dE 4.2`) → **PURE AI v5.2 `IoU 0.580 (+0.163)`**, **rekor akurasi warna `dE 2.8` (33% lebih rendah dari donor Konami!)**, rata-rata `56.1s` CPU.
  - **Rata-rata 2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `IoU 0.581` (`dE 3.8`) → **PURE AI v5.2 `IoU 0.631 (+0.049)` (`dE 3.2`, mengalahkan donor)**.
  - **Seluruh 12 foto memiliki galat warna `dE <= 4.5`** (nol outlier warna!), 9 dari 12 foto mengungguli donor Konami, FMDL 100% valid, dan `dev/smoke_gui.py` lulus **19/19 OK**.

### AI Full Hair Synthesis v5.1 — Tekstur Helai Tajam, Gimbal 2-Warna Padat, Warna Cokelat Akurat & Siluet Samping Rapi (`hairgen.py`)
- **Alur serat helai & ujung bulu tajam pada rambut lurus (`_prepare_strand_atlas`)**:
  - Menambahkan modulasi alur serat vertikal multi-oktaf + pemotongan alpha ujung helai bervariasi (`tip_len = 0.64..0.96`) dan tepi lembut agar rambut lurus AI tampak berhelai tajam ala Konami (bukan potongan persegi/helm).
- **Kepadatan gimbal mahkota & warna cokelat akurat (`_make_dread_lock`, `dye_to`, `material`)**:
  - Gimbal pendek/sedang (`701961`) ditingkatkan ke 135 untaian 3D padat dengan sebaran samping ringkas dan air terjun ke depan (`IoU 0.358 → 0.502`, `+0.458` di atas donor `0.044`!).
  - `dye_to()` dikalibrasi ulang (`lab[0] = p[0] * 1.08 + 14.0`, `c_gain = 1.65` untuk `L >= 40` / `1.45` untuk cokelat gelap) sehingga **sekaligus akurat untuk cokelat gelap maupun cokelat sedang**: `p270039` kini cokelat kastanye hangat (**`Lab [68, 135, 131]`, `dE 3.9`, `C=7.6`, `IoU 0.523 (+0.067)`**) dan `Pablo` cokelat tua alami (**`Lab [27, 133, 132]`, `dE 2.6`, `C=6.4`, `IoU 0.604 (+0.375)`**).
- **Transisi fade mulus, perapian samping-telinga & proteksi telinga (`_estimate_scalp_field`, `_paint_scalp_undercoat`, `regrow`)**:
  - `is_fade` memakai gradien ketebalan kontinu + `min_T_card = 0.0026` pada fade lurus (`Julian` **`0.637 → 0.690 (+0.013)`**, `Camarda` `0.513 (+0.030)`) sambil menjaga `min_T_card = 0.0042` pada fade keriting agar volume crown `Cisse` tetap padat (**`0.673 (+0.004)`, `dE 2.8`**).
  - Potongan lurus ramping non-fade (`Syahrul`) memangkas gumpalan di belakang telinga (`tight_sides`) + undercoat non-fade + kotak proteksi telinga di `_paint_scalp_undercoat` (`Syahrul` **`0.479 → 0.578 (+0.092 di atas base Konami 0.486)`**).
  - Rambut panjang sisir belakang (`635336`) & bahu (`4cb434e7` **`0.507 → 0.533`, `dE 2.0`**) dan poni tirai (`16497807` **`0.777 (+0.643)`, `dE 4.0`**) disempurnakan.
- **Hasil Benchmark 100% Pure AI v5.1 (Tanpa Fallback Donor, `dev/testset/hasil/lembar_hairgen_v51_pure_11kategori.jpg` & `lembar_hairgen_v51_pure_extra.jpg`)**:
  - **Rata-rata 10 Foto 5 Kategori**: Donor Konami `IoU 0.417` (`dE 4.2`) → **PURE AI v5.1 `IoU 0.582 (+0.164)` (`dE 3.3` mengalahkan donor, rata-rata `56.0s` CPU)**.
  - **Rata-rata 2 Foto Ekstra (`Julian`, `Syahrul`)**: Donor `IoU 0.581` → **PURE AI v5.1 `IoU 0.634 (+0.053)`**.
  - **9 dari 12 foto mengungguli donor Konami secara langsung**, seluruh FMDL 100% valid, dan `dev/smoke_gui.py` lulus **19/19 OK**.

### AI Full Hair Synthesis v5 — 100% Sintesis Rambut 3D dari Nol Tanpa Fallback Donor (`hairgen.py`, `fit.py`)
- **Mode 2 (*AI Full Hair Synthesis*) kini 100% murni membangun rambut 3D dari awal tanpa pernah diganti balik oleh donor Konami (`fit.py`)**:
  - Menghapus fallback otomatis ke donor/base Konami dan bypass gimbal pada `hg_mode == 2` sehingga setiap kategori (lurus, poni/curtain, fade/spiky, keriting/afro, panjang 15–28 cm, kepang/gimbal, cepak) selalu disintesis langsung dari foto. (Mode 1 *AI Adaptif* tetap tersedia terpisah bagi pengguna yang menginginkan donor Konami + pahat 3D.)
- **Peningkatan Arsitektur Sintesis 3D v5 (`hairgen.py`)**:
  - **Generator Kepang & Gimbal 3D Tubular Volumetrik (`_make_dread_lock`) + Ombre 2-Warna Otomatis**: Membangun 96–118 untaian 3D berbentuk tabung silang (*crossed-star tube*) 9-segmen yang solid dari 360°, mendukung kepang panjang sebahu terbelah (`p270039`: `IoU 0.455 → 0.517 (+0.062)`, `48s`) maupun gimbal mahkota bergradasi akar hitam ke ujung kuning-oranye (`701961`: `IoU 0.044 → 0.358 (+0.314)`, `dE=3.2`, `two_tone=True`, `51s`).
  - **Arsitektur 4-Lapis Rambut Lurus Anti-Helm**: *Base cap* ditarik lebih dalam (`0.18*T`), kontras & kilau tengah helai antar-kolom diperkuat (`_prepare_strand_atlas` selalu memakai atlas `mat_dir` agar pewarnaan non-template tidak tergelapkan ganda), **Tier-3 poni/curtain berakar 2–5 cm di belakang garis dahi** (`_sample_fringe_crown_roots`), dan **Tier-4 helai *wisp* tipis** di tepi siluet luar.
  - **Penyesuaian Siluet 2D-ke-3D Dua Arah (`_soft_silhouette_fit`)**: Mengembangkan helai yang kurang tinggi/lebar ke luar sekaligus menarik bagian berlebih ke dalam mengikuti `r_photo` pada 180 sudut polar, plus pemangkasan sisi bawah telinga pada rambut lurus pendek (`Syahrul`) dan pelipis fade keriting (`Cisse`).
- **Hasil Benchmark 100% Pure AI v5 (Tanpa Fallback Donor, `dev/testset/hasil/lembar_hairgen_v5_pure_11kategori.jpg` & `lembar_hairgen_v5_pure_extra.jpg`)**:
  - **Rata-rata 10 Foto 5 Kategori**: Donor Konami `IoU 0.417` (`dE 4.2`) → **PURE AI v5 `IoU 0.575 (+0.158)` (`dE 4.3`, rata-rata `55.2s` CPU)**, 100% FMDL valid.
  - Sorotan per foto: `16497807` `0.134 → 0.770 (+0.636)`, `Pablo` `0.229 → 0.625 (+0.396)`, `701961` `0.044 → 0.358 (+0.314, dE 3.2)`, `238282` `0.451 → 0.671 (+0.220, dE 1.1)`, `p270039` `0.455 → 0.517 (+0.062)`, `Camarda` `0.482 → 0.516 (+0.033, dE 1.0)`, `Cisse` `0.669 → 0.681 (+0.012, dE 2.8)`, `Nicola` `0.653 (dE 3.9)`, `4cb434e7` `0.507 (dE 2.3)`, `635336` `0.458`, `Julian` `0.637 (dE 4.2)`, `Syahrul` `0.479`. `dev/smoke_gui.py` lulus **19/19 OK**.

### Audit Putaran 4 — Warna Cokelat Afro AI (`Pablo`), Desaturasi Donor (`78a0aab0`), Cepak Arang (`Nicola`) & Transparansi Penjaga (`hairmatch.py`, `hairgen.py`, `fit.py`)
- **Desaturasi donor gelap berona oranye/hangat berlebih (`hairmatch.recolor_to`)**:
  - Untuk donor gelap yang lebih jenuh dari foto (`5 <= donor_chroma < 8` dan `donor_chroma > want_chroma + 2.0`, mis. `159621` `C=6.3` pada `78a0aab0` `C=3.0`), kini menurunkan saturasi (`hair_sat: -53`, `scalp_sat: -30`) tanpa mengangkat terang ke abu-abu dan tanpa mengubah bentuk. Chroma render `78a0aab0` turun dari `7.8–8.2` ke **`4.0`** (`Lab [12, 128, 132]`, cokelat gelap netral).
- **Warna cokelat tua alami pada helai AI & proteksi rambut hitam netral (`hairgen.dye_to`, `_paint_scalp_undercoat`)**:
  - `dye_to()` kini memisahkan rambut berwarna (`chroma >= 3.0`: kompensasi shading 3D `L * 1.65 + 18`, `c_gain=1.45` tanpa `hair_contrast` gelap → `Pablo` afro cokelat tua **`Lab [15, 130, 130]`, `dE 8.9 → 3.9`, `C=2.8`**, `IoU 0.542`) dari rambut gelap/hitam netral (`chroma < 3.0`, `L <= 45`: dikunci `L <= 26`, `c_gain=1.0`, tidak pernah terangkat ke abu-abu → `4cb434e7` turun dari `L=33` abu ke **`L=18`, `dE 2.0`**).
  - `_paint_scalp_undercoat()` menurunkan target cepak gelap (`h_lab[0] <= 20`, `fade_ramp >= 0.80`) & menetralkan rembesan kulit hangat → `Nicola` cepak arang gelap **`Lab [26, 128, 130]`, `dE 3.9`, `C=2.0`, `IoU 0.653`**.
- **Transparansi keputusan penjaga di `fitcache` & lembar v4.3 + zoom 256 px (`fit.py`)**:
  - `fit.finish_hair` kini menyimpan `hair_guard` (`final`, `ai_iou`, `ref_iou`, `bar`, `ai_de`, `ref_de`) ke `fitcache_{pid}.npz`.
  - **Hasil Benchmark v4.3 (14 Foto + Zoom 256 px, `dev/testset/hasil/lembar_hairgen_v43_11kategori.jpg`, `lembar_hairgen_v43_extra.jpg`, `zoom_audit_hitam_pablo.jpg`)**:
    - Verifikasi rambut hitam netral (zoom 256 px): `Nicola` `L=26`, `Syahrul` `L=14`, `Julian` `L=6`, `16497807` `L=7`, `4cb434e7` `L=18`, `images (1)` `Donor(60139)` cokelat gelap `L=31` (nol abu-abu); `Pablo` cokelat tua `L=15, dE=3.9`.
    - Verifikasi keputusan penjaga (nol regresi): `Pablo`, `238282`, `4cb434e7`, `Nicola` tetap **`Final: AI`**; `Cisse` (`0.813`), `images (1)` (`0.708`), `Camarda` (`0.524`), `635336`, `16497807`, `Julian`, `78a0aab0` memilih **`Final: Donor`**; `p270039`, `701961`, `Syahrul` memilih **`Final: Base`**. Seluruh 14 FMDL valid & `dev/smoke_gui.py` lulus **19/19 OK**.

### Audit Putaran 3 — Penyempurnaan Warna Cepak/Cokelat (`hairmatch.py`) & Perbaikan Celah Poni Adaptif (`hairgen.py`)
- **Kompensasi kulit kepala tembus pada rambut cepak hitam (`hairmatch.photo_features`, `hairgen._paint_scalp_undercoat`)**:
  - Pada potongan cepak sangat pendek di atas kulit kepala pucat (`Nicola`), kulit kepala yang tembus sebelumnya membuat persentil gelap tetap terbaca `L=63, b=125` sehingga memicu `hair_bright +100` / `hair_sat +65` (muncul kilau keperakan/ungu di kolom Donor). Kompensasi luminansi & penetralan rona cepak kini membaca `Nicola` sebagai `[32.5, 128.5, 127.2]` → `recolor = {}` (**Donor hitam bersih `IoU 0.683`, tanpa perak/ungu**), dan undercoat AI cepak digelapkan mendekati arang foto (**`AI Lab [33, 132, 132]`, `dE 5.9`, `IoU 0.650`**).
- **Kejelasan warna cokelat hangat pada `hair_dye` (`hairmatch._dye_opts`)**:
  - Menaikkan `hair_dye_amount` ke `98%` (menghapus sisa rona hijau tekstur donor/base sepenuhnya) dengan kompensasi chroma `1.35x` terhadap desaturasi shading 3D (`p270039`: cokelat hangat bersih di Donor & AI, `Lab [53, 132, 129]`, `dE 3.1`, `C=4.1`).
- **Perbaikan celah segitiga pada poni 3/4 `16497807` (`hairgen.adapt_to_photo`)**:
  - `adapt_to_photo` kini memperhalus gradien poni (`GaussianBlur`) dan hanya menimpa geometri `fit_hair_shape` ketika siluet IoU benar-benar meningkat (`> +0.015` atau arah sisir manual `mode != 0`), menghilangkan robekan/bercak kulit oranye pada poni tampak 3/4 `16497807`.
- **Penjaga AI-vs-donor berbasis SegIoU + warna rambut (`dE`) & ambang donor lurus Konami (`fit.py`)**:
  - Penjaga kualitas kini memeriksa **SegIoU sekaligus galat warna rambut (`dE` ke foto)** untuk kedua sisi: menolak fallback ke donor bila warna donor jauh lebih buruk (`dE > ai_dE + 6.0` & `> 12.0`), memicu fallback bila warna AI menyimpang, serta mensyaratkan keunggulan `+0.05 IoU` untuk menggantikan donor lurus Konami yang sudah sangat cocok (`ref_iou >= 0.58`). Hasilnya `78a0aab0` otomatis memilih donor berponi `159621` (`53.6s`) alih-alih helm prosedural, sementara `Nicola` tetap di cepak AI (`IoU 0.650`, `dE 5.9`, `52.8s`).
- **Verifikasi ulang 14 foto (`dev/testset/hasil/lembar_hairgen_v42_11kategori.jpg` & `lembar_hairgen_v42_extra.jpg`)**:
  - Rata-rata 11 foto: Donor `IoU 0.440` (`dE 4.8`, `35.2s`) → AI `IoU 0.498` (`+0.057`, `dE 4.7`, `54.1s` CPU); 3 ekstra: Donor `0.584` (`dE 6.2`) → AI `0.571` (`dE 6.3`, `78a0aab0` kini rambut donor cokelat berponi mulus `54s`). Seluruh 14 FMDL valid & `dev/smoke_gui.py` lulus **19/19 OK**.

### Audit Putaran 2 — Perbaikan Warna Rambut Cokelat/Cepak (`hairmatch.py`, `gui.py`) & AI Hair v4.2 + Optimasi Kecepatan (`hairgen.py`, `fit.py`)
- **Perbaikan regresi warna rambut cokelat kehijauan (`p270039`) & cepak pucat (`Nicola`) (`hairmatch.py`, `gui.py`)**:
  - **Pewarnaan berbasis `hair_dye` / `scalp_dye` otomatis (`hairmatch._dye_opts`, `recolor_to`)**: Ketika donor netral sangat gelap (`L < 24`) atau berona keliru (mis. base `179216` kehijauan `a=127`) menuju target berwarna hangat (`want_chroma >= 4.0`, mis. cokelat `p270039` `a=133, b=130`) dengan galat vektor kromatik `ab_err > 3.0`, sistem otomatis memakai `hair_dye` berbasis luminansi RGB aktual (bukan pencerahan multiplikatif + desaturasi yang membuat warna abu-abu kehijauan). `scalp_dye` tidak dinaikkan oleh faktor gelap helai agar kulit kepala cepak tidak pernah memutih menjadi perak.
  - **Sampling persentil gelap untuk rambut cepak/tipis (`hairmatch.photo_features`, `hairgen._paint_scalp_undercoat`)**: Untuk potongan cepak di mana kulit kepala tembus di sela helai (`top_area < 1050` atau sebaran luminansi bimodal), warna rambut disampling dari persentil tergelap (`p22`/`p30` di `photo_features`, `p10` di undercoat cepak) sehingga rambut cepak hitam (`Nicola`) tetap gelap alami (bukan pirang/cokelat muda).
  - **Sinkronisasi `hair_dye` / `scalp_dye` di GUI (`gui._hair_recolor`)**: Warna `dye` (`0xRRGGBB`) dan kekuatannya ikut diteruskan saat memilih donor di Tab 02.
- **Penyempurnaan AI Hair v4.2 & Optimasi Kecepatan CPU ~54 detik (`hairgen.py`, `fit.py`)**:
  - **Pewarnaan ulang base sendiri & penjaga `SegIoU` aktif untuk base non-template + GUI (`fit.py`)**: Ketika `hair.transplant` dilewati pada base non-template (`p270039` `179216`, `Syahrul` `15159`), slider warna donor yang gagal dicangkok tidak lagi diterapkan ke rambut bawaan base; sistem menghitung ulang `recolor_to` terhadap warna rambut base sendiri (`p270039` `dE 6.4 -> 3.1`, cokelat hangat `Lab=[53, 132, 129]`, `C=4.1`). Penjaga `SegIoU` kini mengukur `own_iou` base non-template sebelum `regrow()` dan menyimpan `best_hair_dir` pada pemanggilan GUI eksplisit, sehingga `Syahrul` otomatis kembali ke rambut base sendiri (`IoU 0.486` vs `0.120` sebelumnya) di GUI maupun CLI.
  - **Tanpa kontaminasi kulit kepala material donor (`fit.py`)**: Mode 2 tidak lagi menimpa cat kulit kepala/cambang milik donor material (`231`) ke tekstur wajah base (`238282` sisi pelipis kini bersih tanpa tepi abu-abu).
  - **Filter 4 kolom helai lurus murni (`hairgen._prepare_strand_atlas`)**: Memfilter kolom lurus kontinu (`sr >= 7.0`, `density >= 0.35`, menjaga 4 kolom terbaik `231`) + deteksi *curtain bangs* diperluas (`fr_q85`), menghasilkan poni lurus alami pada `16497807` (`IoU 0.134 -> 0.738`, `dE 5.9`).
  - **Optimasi kecepatan CPU (~44–65% lebih cepat)**: Cache `hairgen.material()` di `st['ai_material']` lintas pass `crown_gap`, cache `hair_look.jsonl` di memori (`_LOOK_CACHE`), `_paint_scalp_undercoat` menjalankan `uv_bake`/`_nearest`/`push_pull` pada `<= 512 px` lalu upscale halus ke resolusi penuh, `rendered_seg_iou` render cepat 1x `192 px` (sekaligus mendukung `return_lab=True`), serta anggaran segitiga Konami ramping (`~6k–9.7k` tris dengan kartu 12% lebih lebar).
- **Hasil Benchmark v4.2 (11 Foto 5 Kategori + 3 Ekstra, `dev/testset/hasil/lembar_hairgen_v42_11kategori.jpg` & `lembar_hairgen_v42_extra.jpg`)**:
  - **11 Foto 5 Kategori**: Rata-rata **Donor `IoU 0.440` (`dE 5.8`, `35.2s`) → AI v4.2 `IoU 0.550` (`+0.110`, `dE 5.0`, `54.2s` CPU)**, FMDL 100% valid.
  - **3 Ekstra (`Julian`, `Syahrul`, `78a0aab0`)**: Rata-rata **Donor `IoU 0.584` (`dE 5.6`) → AI v4.2 `IoU 0.584` (`dE 2.8`)**. `Syahrul` otomatis fallback ke base sendiri (`0.486`), `p270039` cokelat hangat di Donor & AI (`Lab [53,132,129]`, `dE 3.1`, `C=4.1`), `Nicola` cepak gelap (`Donor IoU 0.677`, `AI IoU 0.637`), `16497807` lurus berponi (`0.738`), `238282` (`0.656`, `dE 1.1`, `49s`), `78a0aab0` (`0.628`, `dE 2.8`, `48s`). `dev/smoke_gui.py` lulus **19/19 OK**.

### Perbaikan Warna Rambut Gelap Abu-abu (`hairmatch.py`) & Penyempurnaan AI Hair v4.1 (`hairgen.py`, `fit.py`)
- **Perbaikan warna rambut gelap menjadi abu-abu/kecokelatan (`hairmatch.py`)**:
  - Menghapus pengecualian angkat donor sangat hitam (`L < 14`) pada `recolor_to` yang sebelumnya memicu `hair_bright +100` & `hair_sat -90` pada foto berambut hitam (`78a0aab0` kini `{}` → tetap hitam/cokelat gelap alami).
  - Membatasi desaturasi negatif pada `recolor_to` ke `sat >= -35` (desaturasi `-90` hanya diizinkan untuk rambut putih/perak `L > 125`, chroma `< 8`) serta mengapit `scalp_sat` & `scalp_bright` ke `[-30, +30]` sehingga rambut cepak gelap (`nicola`) tidak lagi luntur menjadi abu-abu pucat.
- **Penyempurnaan AI Hair v4.1 (`hairgen.py`, `fit.py`)**:
  - **Atlas helai lurus murni vs keriting (`_atlas_score`, `POOL_CACHE = hairgen_pool_v41.json`)**: Menyaring rasio kelurusan vertikal aktual (`gx / gy >= 4.5` untuk lurus → memilih atlas lurus Konami `231`, `sr=7,73`, menolak atlas bergelombang `47819`, `sr=3,59`; `<= 2.4` untuk keriting → `138679`).
  - **Sisiran lurus koheren, poni tirai & poni penuh (`_estimate_scalp_field`, `_make_ribbon`)**: Rambut lurus kini memakai penampang datar (`camber 0,9 mm`) tanpa gelombang keriting, deteksi poni & *curtain bangs* memakai persentil ke-78 (`16497807` `SegIoU 0,341 → 0,814 (+0,474)`, `images (1)` `0,677 → 0,813 (+0,136)`), serta alur sisiran satu arah untuk rambut lurus (`Julian`, `Syahrul`).
  - **Rambut panjang 15–28 cm**: Mendukung pita 10-segmen mengikuti gravitasi berdasarkan panjang jatuh foto & suara kategori panjang donor (`4cb434e7`, `635336`), termasuk mode disisir ke belakang di balik telinga saat sisi bawah tipis.
  - **Variasi terang/kontras helai per kartu (`_prepare_strand_atlas`)**: Mengganti atlas hitam polos pada base non-template (`Syahrul` `15159`) dengan atlas lurus terverifikasi dan memberi variasi tonal antar-kolom + kilau tengah helai ala Konami.
  - **Penjaga kategori gimbal & anti-regresi `SegIoU` otomatis (`fit.py`, `hairgen.rendered_seg_iou`)**: Kategori gimbal/kepang (`pc >= 0,72`, `p270039`, `701961`) atau hasil generatif yang `SegIoU`-nya di bawah donor (`ai_iou < donor_iou - 0.03`) otomatis beralih ke adaptasi 3D pada donor terbaik agar mode AI tidak pernah lebih buruk dari donor.
- **Hasil Benchmark 11 Foto 5 Kategori (`dev/testset/hasil/lembar_hairgen_v41_11kategori.jpg` & `lembar_hairgen_v41_extra.jpg`)**:
  - **Rata-rata 11 foto (5 kategori)**: Donor `SegIoU 0,463` → **AI v4.1 `0,564` (`+0,102`)** (waktu rata-rata `84s` CPU, FMDL 100% valid).
  - Rincian per foto: `635336` `0,472 → 0,516 (+0,044)`, `4cb434e7` `0,552 → 0,472` (rambut panjang 23 cm penuh pada base non-template), `Pablo` `0,236 → 0,583 (+0,347)`, `Cisse` `0,677 → 0,733 (+0,056)`, `238282` `0,440 → 0,661 (+0,221)`, `p270039` `0,465 → 0,462`, `701961` `0,080 → 0,067`, `Nicola` `0,641 → 0,571`, `Camarda` `0,512 → 0,517 (+0,005)`, `images (1)` `0,677 → 0,813 (+0,136)`, `16497807` `0,341 → 0,814 (+0,474)`; ekstra `78a0aab0` `0,597 → 0,599 (+0,002)`. `dev/smoke_gui.py` lulus **19/19 OK**.

### Perombakan Total AI Hair v4 — Sintesis Mesh 3D Multi-Lapis Native FMDL (`fmdl.py`, `hairgen.py`, `gui.py`, `lang.py`)
- **Akar masalah AI Prosedural v3.1 pada `Julian Guevara` ditemukan & dibongkar tuntas**:
  - Donor material lama (`156823`) ternyata memiliki 360 *placeholder quad* berukuran 0,5–0,8 mm yang disembunyikan Konami `-68 mm` di dalam tengkorak (`fox_hair_transfer_mat`) serta `fox_head_shell` yang masuk `-37 mm` di dalam kepala, sehingga `regrow()` lama hanya menghasilkan segelintir bercak hitam melayang di atas kulit kepala.
- **Sintesis Geometri Mesh FMDL Native (`fmdl.replace_mesh_geometry`)**:
  - Menulis langsung buffer posisi (`float32`), normal luar (`half4`), tangen arah helai untuk specular anisotropik Fox Engine (`half4`), vertex color AO akar-ke-ujung, bobot rig `sk_head` penuh (`bw=255`), UV0 (`half2`), indeks segitiga ber-*winding* searah jarum jam FMDL (`uint16`), seluruh entri LOD, dan kotak pembatas (*bounding box*) ke dalam `hair_high.fmdl`.
- **Arsitektur AI Generatif 3D v4 (`hairgen.py`) — Penutupan Kulit Kepala 100% Tanpa Celah**:
  - **Analis Atlas Helai Otomatis (`analyze_atlas`)**: Memindai kanal alpha & gradien helai horizontal `hair_parts_bsm_alp.ftex` untuk menemukan kolom helai lurus/keriting Konami yang sahih sekaligus menolak blok ikat kepala/jenggot, serta memberi skor kontras helai internal (`p90-p10`) agar helai tampak tajam & tidak rata hitam pekat (`RGB 16`).
  - **Subdivisi Kulit Kepala & Medan Ketebalan 360° per Zona (`_subdivide_scalp`, `_estimate_scalp_field`)**: Mengukur ketebalan radial foto terhadap tengkorak di seluruh sudut polar (`top`, `hi_side`, `lo_side`), memisahkan jenggot tebal dari rambut panjang (di luar lebar rahang/telinga), dan mendeteksi otomatis *fade*, *spiky*, *curly/afro*, *poni*, *panjang*, serta *cepak/buzz*.
  - **3 Lapisan Terintegrasi ala Konami (~10.000–12.000 vertex, ~550–580 kartu pita 3D melengkung)**:
    - *Layer 0 (Base Cap)*: Tutup dasar searah alur helai bebas sambungan UV (*periodic azimuth*) tepat di atas kulit kepala — mustahil ada bercak botak di ubun-ubun, pelipis, maupun belakang kepala.
    - *Layer 1 (~300–330 kartu dalam)*: Kartu pita 3D berlengkung penampang (*cambered*), lebar 26–48 mm, disebar merata (*farthest-point*) dengan tumpang tindih 2,5x–3,5x.
    - *Layer 2 (~200–244 kartu luar & garis rambut dahi)*: Membentuk siluet luar, tekstur *spiky* / *helical curl* afro / rambut panjang jatuh mengikuti gravitasi, baris kunci garis rambut dahi, dan penyesuaian siluet 2D lunak tanpa membuang/mengempiskan satu pun kartu.
    - Untuk potongan cepak sangat pendek (*buzz cut* seperti `nicola`), sistem melukis kulit kepala cepak berbintik halus tanpa menaruh kartu melayang.
  - **Cat Undercoat & Barber Skin Fade (`_paint_scalp_undercoat`)**: Melukis dasar kulit kepala + gradasi *skin fade* yang halus dan khusus dibatasi pada UV kulit kepala/dahi/tengkuk (`nape_erase_y` membersihkan sisa garis tengkuk donor, nol rembesan ke leher/mata/pipi).
- **UI & Verifikasi 7 Kategori (`dev/testset/hasil/lembar_hairgen_v4_7kategori.jpg`)**:
  - Label Mode 2 di Tab 02 (`gui.py`, `lang.py`) diperbarui menjadi **`AI Generatif 3D (Sintesis Rambut Penuh)`**.
  - Diverifikasi visual (Depan, 3/4, Samping) + validitas *winding* FMDL & OpenGL pada 7 kategori: `Julian Guevara` (`11.468 v`, `93,8%` CW keluar), `Syahrul Trisna` (`11.782 v`, `94,8%`), `Walisson Maia` (`9.900 v`, `88,1%`), `Pablo Oliviera` afro penuh (`11.642 v`, `96,3%`), `16497807` poni berlapis (`11.560 v`, `93,2%`), `635336` rambut panjang (`10.789 v`, `96,1%`), dan `nicola` cepak bersih (`100%`). `dev/smoke_gui.py` lulus **19/19 OK**.

### Evaluasi 11 Kategori & Penyempurnaan AI Hair v3.1 (`hairgen.py`, `gui.py`, `lang.py`)
- **Mode 1 — AI Adaptif (`hairgen.adapt_to_photo`) berbasis render alpha-tested & penjaga anti-regresi**:
  - Mengukur siluet rambut terlihat langsung dari `hairfit.coverage` (di 384px, ~15x lebih cepat pada foto HD/4x) sehingga mampu menangkap asimetri kiri/kanan, poni melengkung, dan sisi rambut panjang yang tidak terjangkau 4 slider simetris `fit_hair_shape`.
  - Dilengkapi penjaga IoU otomatis (mempertahankan geometri `fit_hair_shape` bila tidak ada peningkatan IoU) dan `_paint_hairline_uv` yang menyuplik warna cat kulit kepala milik donor sendiri (`push_pull`) serta melewati pengecatan tambahan di bawah poni menggantung 3D (`has_hanging_fringe`, memperbaiki bayangan gelap di dahi `16497807`).
- **Mode 2 — AI Prosedural (`hairgen.regrow`) ditingkatkan & ditandai jujur `(eksperimen)`**:
  - Pemilihan material kini menggabungkan `photo_straightness` (`ps < 0.50`) sehingga foto keriting/ikal (`Walisson`, `Pablo`, `cisse`, `p270039`, `701961`) otomatis memakai material keriting (`44943`), bukan lurus (`156823`).
  - Penanaman helai memakai *clumping* 2–3 kartu per jangkar, lapisan dalam padat (55%), baris pengunci hairline dahi, dan kliping ketat ujung kartu terhadap siluet 2D `photo_hair`.
  - Ditandai secara eksplisit di UI Tab 02 sebagai **`AI Prosedural — Helai Berlapis (eksperimen)`** (bawaan tetap Donor Normal / Mode 1 Adaptif).
- **Benchmark kuantitatif & visual 11 foto di 5 kategori rambut** (`dev/testset/hasil/lembar_hairgen_11kategori.jpg` & `lembar_hairline_closeup.jpg`):
  - **Rata-rata 11 foto (*Panjang, Keriting/Afro, Gimbal, Cepak/Botak, Poni*)**:
    - `SegIoU` (render segmenter vs foto): Donor `0,588` → **Mode 1 `0,610` (`+0,022`)** | Mode 2 `0,502`.
    - `CamIoU` (coverage kamera foto vs foto): Donor `0,398` → **Mode 1 `0,424` (`+0,025`)** | Mode 2 `0,402`.
  - Lompatan terbesar Mode 1: `238282` (`SegIoU +0,169`), `16497807` (`+0,081`), `p270039` (`+0,034`), `701961` (`CamIoU +0,128`), `cisse` (`CamIoU +0,018`).

### Redesign UI Studio Modern + 5 Pilihan Tema Warna (`gui.py`, `lang.py`, `dev/smoke_gui.py`)
- **Tata letak Studio baru yang minimalis & informatif (`gui.py`)**:
  - **Navigasi pindah ke Sidebar Kiri (`226px`)**: Alur kerja bernomor `01 Foto & Profil` s/d `06 Pasang ke Game`, pemisah `SISTEM` → `07 Pengaturan`, plus kartu ringkas pemain aktif di bagian bawah sidebar.
  - **Top Menu Bar baru (`QMenuBar`)**: `File` (*Proyek Baru, Buka Proyek, Simpan Proyek, Generate Massal, Export & Pasang, Keluar*), `Edit` (*Reset Bentuk/Tekstur/Rambut*), `Library` (*Bangun Library, Kelola Sumber Base*), `Tampilan` (*Toggle Log Drawer, Tema Warna*), dan `Bantuan`.
  - **Header Bar ringkas di atas workspace**: Menampilkan judul langkah aktif, pill status pemain aktif, serta tombol cepat **Simpan** dan **Export Face**.
  - **Collapsible Log Drawer**: Panel log bawah tersembunyi secara default agar area kerja lebih lega, dapat dibuka/tutup lewat status bar (`▲ Tampilkan Log`) atau `Ctrl+``, dan otomatis terbuka bila terjadi error.
- **5 Pilihan Tema Warna Aksen (`THEMES` + `build_style`)**:
  - **Cobalt Blue** (bawaan), **Emerald Studio**, **Crimson Red**, **Amber Pro**, dan **Monochrome** — dapat diganti *live* tanpa restart dari menu `Tampilan → Tema Warna` maupun Tab `07 Pengaturan`, dan tersimpan otomatis di `gui_settings.json`.
- **Terjemahan & Uji**: `lang.py` kini menerjemahkan `QMenu` & `QAction` beserta seluruh label baru; `dev/smoke_gui.py` ditambah uji navigasi sidebar, 5 tema warna, dan log drawer (**19/19 OK**).

### Penyempurnaan Sambungan Tekstur Pipi/Pelipis (`texproj.py`) & Perombakan Total Rambut AI v3 (`hairgen.py`, `fit.py`, `gui.py`, `lang.py`)
- **Penghapusan garis sambungan (seam) pipi samping & pelipis (`texproj.py`)**:
  - Menghapus hard boolean cutoff `np.where(cover > 0.01, mb, base)` yang sebelumnya memotong paksa transisi frekuensi rendah piramida Laplacian dan meninggalkan garis lengkung vertikal di pipi samping/pelipis (`Walisson Maia`, `Pablo Oliviera`, `cisse`); diganti dengan `multiband(..., levels=6)` + fade luar halus berbasis Gaussian (`outer`).
  - Menambahkan ekstrapolasi `push_pull` dari piksel inti bersih (`cover > 0.35`) sebelum `multiband` agar piksel pinggir foto yang miring/berbayangan tidak merembes ke piramida Laplacian sebagai pita gelap.
  - Melebarkan transisi batas depan telinga (`ear_z`) dari 8 mm menjadi **18 mm**, blur tepi adaptif skala tekstur (`max(size/256, 3.0)`), `seam_correct` 2x lebih lebar (`sig = size / 32`), serta default yang lebih lembut: `feather = 5`, `shrink = 6`, `side_limit = 18`.
  - Verifikasi visual (`dev/testset/hasil/lembar_verifikasi_seam.jpg`): garis sambungan pada `Walisson Maia` (`skin_dE 6,4 → 5,8`), `Pablo Oliviera` (`10,4 → 8,7`), dan `cisse` (`2,0 → 1,5`) hilang mulus menyatu dengan telinga & leher.
- **Perombakan Total Rambut AI v3 (`hairgen.py`, `fit.py`, `gui.py`, `lang.py`)**:
  - **Mode 1 — AI Adaptif (3D Sculpt + Hairline) (`hairgen.adapt_to_photo`)**: Mulai dari topologi rambut Konami yang bersih, membentuk ulang seluruh siluet 3D (mahkota, pelipis, samping, belakang, poni) mengikuti masker foto lewat medan kontur polar & kolom poni yang terregulasi (*root anchoring*, penjaga benturan kulit kepala `>= 1,5 mm`, batas regangan edge `<= 1,28`, serta *comb-flow steering* opsional), dan melukis ulang garis rambut dahi/pelipis pada `face_bsm_alp.ftex` (`_paint_hairline_uv`). Menghasilkan kualitas rambut 3D setara rambut donor Konami yang pas dengan siluet foto.
  - **Mode 2 — AI Prosedural (Helai Berlapis) (`hairgen.regrow`)**: Menggantikan penanaman acak & cangkang polos v2 dengan pembacaan medan aliran helai 2D foto (*structure tensor*), penutup volume `fox_head_shell` 55% (anti celah botak), dan penanaman kartu terstruktur berbasis cincin konsentris 2 lapisan (*inner volume* + *outer curved Bezier*).
  - Verifikasi visual pada `Syahrul Trisna`, `Luiz Gustavo`, dan `Walisson Maia` di `dev/testset/hasil/lembar_verifikasi_hairgen_v3.jpg`; `dev/smoke_gui.py` lulus **18/18 OK**.

### Perbaikan 3 Temuan QC Tambahan (`Luiz Gustavo`, `Pablo Oliviera`, `238282`) (`library.py`, `hairmatch.py`)
- **Bentuk wajah `Luiz Gustavo` kembali tajam (`1,54 → 0,83`, lebih baik dari rilis `0,89`) (`library.py`)**:
  - Sebelumnya bobot Procrustes `2,5x` pada mata/alis/hidung dan penurunan rahang ke `0,6x` saat mulut tertutup membuat base `42378` (tepi pipi/pelipis meleset hingga 5% — tidak diperbaiki `refine(only=EYE+LIPS)` saat FLAME aktif) mengalahkan `131552` dengan selisih 0,00004.
  - Bobot tulang inti diseimbangkan ke **`1,5x`**, kontur rahang tetap **`1,0x`** saat mulut tertutup (`0,7x` bibir; turun ke `0,25x` hanya saat mulut terbuka/senyum lebar), dan bobot rasio proporsi wajah `face_ratios` dinaikkan dari `0,08` → **`0,12`**.
  - Hasil: `Luiz Gustavo` kembali memilih base **`131552`** (`shape = 0,83`, `precision pass = 0,39 mm`) sementara `nicola` (`130060`), `Syahrul Trisna` (`141308`), `Walisson Maia` (`129508`), `adi` (`151931`), `635336` (`156853`), dan `cisse` (`153575`) tidak mengalami regresi.
- **`Pablo Oliviera` kembali memilih rambut afro (`34102`, `siluet 0,942`) bukan gimbal (`138649`) (`hairmatch.py`)**:
  - Sebelumnya syarat `or ps < 0.45` pada `curly_from_coh` tetap menjatuhkan penalti penuh `-0,16` pada donor afro mekar (`34102`, `curly=False`, `strand_straight=0,968`) meski DINOv2 sudah tegas membaca foto bukan gimbal (`pc = 0,358`).
  - Kini `curly_from_coh` menghormati pembacaan DINOv2 (`pc >= 0.48`): `Pablo Oliviera` langsung kembali ke afro **`34102`** (`siluet 0,942`), `cisse` (`pc = 0,602, ps = 0,507`) tetap keriting pendek **`101191`**, dan `Walisson Maia` mendapat **`106513`** (`siluet 0,802`, `hair_dE = 4,8`).
- **Pewarnaan donor rambut hitam pekat (*vantablack*) seperti `133440` pada `238282` (`hairmatch.py`)**:
  - Donor `133440` memiliki albedo rambut sangat gelap (`L = 9`, nyaris `RGB(8,7,7)`) sehingga sebelumnya dilewati oleh `recolor_to` (`L <= DARK_L`) melawan foto `238282` (`L = 27`) dan memberi `hair_dE = 7,9`.
  - `recolor_to` kini menjaga lantai kecerahan alami (`L >= min(photo_L - 6, 22)`) khusus untuk donor *vantablack* (`donor_L < 14`, `photo_L >= 22`) tanpa memengaruhi donor hitam normal (`L = 17..28`). Pada `238282`: `hair_dE` turun `7,9 → 6,4`, `shape` membaik `3,90 → 3,38`, `crown = 0,008`. (Lembar verifikasi: `dev/testset/hasil/lembar_verifikasi_claude3.jpg`.)

### Perbaikan Dagu/Jenggot (`nicola`), Kepala/Dahi Lonjong (`Syahrul Trisna`, `Walisson Maia`), & Pindah Rambut AI ke Tab 02 (`library.py`, `fit.py`, `gui.py`, `lang.py`)
- **Penalti base berjenggot panjang (`library.py`)**:
  - Base Konami dengan kategori `beard == 'long'` (`donor_style.json`, ±7% library) kerap memiliki mesh dagu/rahang bawah yang dibesarkan/melorot untuk menyangga jenggot 3D panjangnya, sehingga membuat dagu dan jenggot tampak aneh/membengkak bahkan pada pemain berjenggot biasa (seperti `nicola` pada base `173699`) maupun pemain bersih (`Walisson Maia` pada base `116150`, yang juga berdahi raksasa `0,506`).
  - Kini `library.rank` memberi penalti `0,005` pada base `beard == 'long'` untuk semua foto (karena jenggot 3D dicangkok terpisah via `beard3d`), serta memperluas preferensi base bersih terhadap `beard == 'full'` (+`0,004`) saat `chin < 0.22` dan `jaw < 0.22`.
  - Hasil: `nicola` berganti ke base **`130060`** (`shape 74,4`, dagu & jenggot kembali tegas/natural, `crown +0,2 mm`); `Walisson Maia` berganti ke base **`129508`** (`shape 72,9`, `beard none`, proporsi dahi mendekati foto).
- **Kompresi otomatis tengkorak & dahi yang terlalu tinggi/lonjong (`fit.py`)**:
  - Sebelumnya `fit.crown_gap` melewatkan penyesuaian tinggi kepala kapan pun donor berambut `volume > 6 mm` atau foto berambut puncak tebal (`want - want_skin > 0.30`), sehingga tengkorak/dahi yang terlalu tinggi ke atas tetap dibiarkan lonjong (mis. `Syahrul Trisna` pada base `141308`: `build 0,820` vs `photo 0,656` = `-21,6 mm`, dan dahi telanjang `Walisson Maia`: `build 0,414` vs `photo 0,364`).
  - Kini aturan larangan tetap berlaku untuk **menarik ke atas** (`gap > 0`, batas `+8 mm`), tetapi **kompresi ke bawah** (batas `HEAD_AUTO_DOWN = 12 mm`) tetap berjalan bila: (1) dahi kulit telanjang build lebih tinggi dari foto (`skin_gap < -5 mm`), atau (2) tinggi kepala+rambut build serta tengkorak dasarnya jauh melampaui foto (`gap < -8 mm` dan `bald > want - 0.10`).
  - Verifikasi visual (`dev/testset/hasil/lembar_verifikasi_final.jpg`): `Syahrul Trisna` otomatis dikompresi `-12,0 mm` menjadi bulat proporsional seperti foto; `Walisson Maia` dikompresi `-5,5 mm` + `hair_fringe +12 mm` sehingga dahi & kepalanya kembali proporsional; `nicola`, `Luiz Gustavo`, dan `adi` tetap tajam tanpa regresi.
- **Opsi checkbox Rambut AI dipindah ke Tab 02 (`gui.py`, `lang.py`, `dev/smoke_gui.py`)**:
  - Kontrol **Rambut 3D dari foto (AI)** dipindahkan dari Tab 03 (`Bentuk & Tekstur → Rambut`) ke **Tab 02 (`02 GENERATE`)** tepat di bawah pemilih model donor rambut (`HairGenValue`), berupa **checkbox** `Generate rambut dengan AI (dari foto)`.
  - Bila dicentang, dropdown model donor rambut & strip kandidat otomatis non-aktif, pratinjau menampilkan `Rambut AI (dari foto)`, dan pilihan **Mode** (*Tanam ulang helai (AI dari foto)* / *Cangkang mengikuti foto*) serta **Arah sisiran** (termasuk *Belah tengah*) muncul di bawahnya. Bila tidak dicentang, pemilihan model donor berjalan seperti biasa.
  - Terjemahan Inggris diperbarui di `lang.py` dan diuji lewat uji baru di `dev/smoke_gui.py` (**18/18 OK**).

### Perbaikan Kepala Ketarik/Panjang, Rambut Keriting, Warna Lengan/Paha Sepaket Export, HairFit 4-Arah, & Percepatan Build Library
- **Bug rambut keriting dapat rambut lurus (`fit.py`, `hairmatch.py`)**:
  - `fit.py` kini menyimpan foto asli (`rgb_raw`) sebelum `closed_mouth` untuk `pick_hair` dan `hairgen`: sebelumnya `closed_mouth` menggeser bacaan `photo_curly` `cisse` (`0,602 → 0,561`) sehingga jatuh di bawah ambang dan memilih rambut lurus `60262`, serta menggeser `227081` (`0,548 → 0,618`).
  - Di `hairmatch.py`, `curly_conf` kini menggabungkan AI `photo_curly` DAN `photo_straightness` (`ps < 0.55`), bukan `elif`: memperbaiki `cisse` (`60262` lurus → **`101191` keriting pendek**) dan `Walisson Maia` (`ps = 0,41`).
- **Bug kepala ketarik tajam (`nicola`), kepala/dahi terlalu panjang (`Walisson Maia`, `227081`)**:
  - `library.HORN_MM` diturunkan dari `6,3` ke **`5,5 mm`** sehingga base bertanduk dahi tajam seperti `136765` (`6,09 mm`, penyebab sudut tajam di dahi kanan atas Nicola) otomatis dihindari.
  - `fit.crown_gap` kini memeriksa ketebalan rambut puncak foto (`want - want_skin > 0.30`): bila foto punya rambut tebal di atas kepala (`Walisson Maia = 0,401`, `cisse = 0,407`), tinggi rambut tidak lagi disalahartikan sebagai tengkorak.
  - Koreksi tinggi kepala otomatis dibatasi `HEAD_AUTO_MAX = 0.008` (**±8 mm**; slider manual GUI tetap ±20 mm) agar tidak pernah menarik dahi/kepala menjadi lonjong ekstrem atau melipat `head_shell`.
- **Warna kulit lengan & paha sama persis dengan wajah/leher + sepaket export (`body.py`, `export.py`)**:
  - Bug di `body.face_skin`: sebelumnya memakai `texproj.SKIN_BOX` (`v = 0.45..0.70`) yang ikut mencuplik kumis, bibir, dan jenggot hitam, menjatuhkan kecerahan lengan & paha pemain berjenggot hingga **-26 poin Lab** (cokelat gelap di Nicola).
  - Kini `body.face_skin` mengambil pipi bersih di atas kumis (`v = 0.38..0.55`, bebas rambut/jenggot/bayangan hidung) dipadukan 70/30 dengan kulit leher bawah (`v = 0.80..0.94`). Hasil uji pada 4 pemain (`nicola`, `227081`, `cisse`, `Walisson`): selisih warna wajah vs lengan/paha turun menjadi **`dE = 0,2–1,3`** (nyaris identik 100%).
  - `export.py` memverifikasi & melaporkan kelengkapan `arm_bsm.ftex` dan `thigh_bsm.ftex` di setiap paket export (folder, `.zip`, dan Sider) agar wajah selalu sepaket dengan kulit tangan & kaki tanpa perlu ubah skin tone di game.
- **Penyesuaian bentuk rambut donor 4-dimensi (`hairfit.py`) & opsi rambut dari foto (`hairgen.py`, `fit.py`)**:
  - `hairfit.py` kini otomatis menyesuaikan **4 dimensi** rambut donor terhadap foto: tinggi atas (`hair_top`), volume pelipis (`hair_volume`), lebar samping (`hair_sides`), dan panjang garis poni (`hair_fringe`), tetap dilindungi batas regangan `_stretch <= 1.25`.
  - `hairgen.py` menambah arah sisiran **Belah tengah** (`DIRS` indeks 5), dan `fit.py` menghormati pilihan manual mode *Rambut 3D dari foto* (`hair_gen = 1`) tanpa membatalkannya secara diam-diam oleh flag `buzz`.
- **Percepatan Build Library (`hairmatch.py`, `beard3d.py`, `library.py`, `gui.py`)**:
  - Langkah `hairmatch.py colors` + `hairmatch.py looks` digabung menjadi satu pass cepat **`hairmatch.py visual`** (`index_visual`): sekali `load_scene`, render native `256px` (internal 512px, bukan 1024px) yang langsung dipakai ulang untuk warna & masker look.
  - `beard3d.py index` melewati ~74% face klimis (`beard == 'none'` di `donor_style.json`) dan merender di `512→256px` (bukan `1024px`).
  - `library.default_workers()` dinaikkan batasnya dari 8 ke **12 worker**.

### Kalibrasi Albedo Kulit In-Game PES (`texproj.pes_skin_target`) & Penyempurnaan Lanjutan Rambut (`hairmatch.py`)
- **Kalibrasi Albedo Kulit In-Game PES (`texproj.pes_skin_target`, `texproj.harmonize_base`)**:
  - Masalah sebelumnya (hasil QC dengan Claude): menyelaraskan base langsung ke warna kulit foto mentah membuat foto studio yang *overexposed* / pucat (`L* = 72–80`, misal `116934015`, `78a0aab0`, `16497807`) atau lampu neon dingin (`227081`, `C* = 12,7`) ikut diterjemahkan mentah-mentah ke `face_bsm_alp.ftex`, berisiko terlihat terlalu terang / *glowing* / pucat di bawah pencahayaan Fox Engine in-game PES.
  - Pengukuran gamut 400 tekstur `face_bsm_alp.ftex` asli Konami di `library/` menunjukkan albedo in-game PES selalu berada di rentang **`L* = 24,5–59,3`** (median `47,8`), `a* = 7,9–18,7`, `b* = 8,5–21,2`, `C* = 11,6–27,5`.
  - Solusi (`texproj.pes_skin_target`): memetakan median kulit bersih foto ke target albedo in-game PES (`L_pes = clip(0.575 * Lp + 11.0, 23.5, 58.0)`), serta memadukan 55% rona asli pemain + 45% pusat alami Konami sesuai tingkat kecerahan dengan *soft clamp* gamut sehat (mengobati foto pucat/neon dingin sekaligus meredam kamera *over-saturated*, sambil mempertahankan kulit gelap secara utuh).
  - `harmonize_base` kini menyelaraskan telinga/leher/pelipis base ke target albedo PES tersebut, dan nilai bawaan disempurnakan menjadi **`skin_match = 75%`**, **`base_color = 15%`**, **`delight = 25%`**, **`shrink = 5%`**: warna kulit foto ikut ditarik 75% ke target albedo PES yang seragam dengan leher/telinga/lengan, sementara fitur mikro wajah tetap 85% asli foto (bebas *waxy* dan bebas bercak).
  - Verifikasi render 6 kasus ekstrem (`dev/testset/hasil/lembar_pes_albedo_test.jpg`): `116934015` (studio pucat `L*=79,6` → `L*=61,9, C*=23,2`), `227081` (neon dingin `C*=12,7` → `L*=51,7, C*=17,9`), `78a0aab0` (`L*=77,8, a*=5,7` → `L*=58,9, a*=13,0`), `adi` (`L*=48,0, C*=24,3`), `cisse` (`L*=33,7`), `Pablo Oliviera` (`L*=46,2`).
- **Penyempurnaan Lanjutan Pemilihan Rambut (`hairmatch.py`)**:
  - Menambahkan kemiripan profil proyeksi baris/kolom (`PROFILE_W = 0.08`) untuk menangkap keseimbangan tinggi/lebar siluet rambut secara global.
  - Menambahkan penalti kepala tipis/hampir botak (`THIN_TOP_AREA = 750`, `THIN_TOP_PENALTY = 0.10`) terhadap donor `medium`, memperbaiki `nicola.jpg` agar tidak lagi memilih rambut `medium` tebal (`137100` → `100948` pendek tipis) dan menaikkan `238282` ke rank 9.
- **Uji regresi**: `dev/smoke_gui.py` diperbarui sesuai default baru (`base_color=15, delight=25`) dan lulus **17/17 OK**.

### Peningkatan algoritma pemilihan Base Face, Rambut, dan Jenggot (`library.py`, `hairmatch.py`, `beard.py`, `beard3d.py`)
- **Pemilihan Base Face lebih presisi secara struktur tulang & kebal ekspresi (`library.py`)**:
  - **Weighted Procrustes ter-vektorisasi (`_landmark_weights`)**: Mengganti RMS 468 titik sama rata (yang sebelumnya terganggu oleh senyum lebar/mulut terbuka dan jenggot lebat) dengan Procrustes berbobot fitur tulang inti: mata, alis, dan hidung diberi bobot **2,5x**, sedangkan bibir & rahang bawah diturunkan ke **0,6x** (dan otomatis **0,2x** saat mulut terbuka / tersenyum lebar seperti `635336` dan `238282`). Sekaligus mempercepat komputasi ranking 9.336 base menggunakan SVD batch NumPy.
  - **Rasio proporsi struktural wajah (`face_ratios`)**: Menambahkan 8 rasio proporsi wajah tahan-pose (jarak mata/lebar wajah, panjang midface, rasio rahang, proporsi hidung & mata, tinggi alis) agar bentuk kepala keseluruhan (misal lonjong vs bulat pada `nicola.jpg`, `adrien-rabiot-beard`, `Syahrul Trisna`) lebih dekat sejak pemilihan base.
  - **Penalti warna kulit non-linear pasca `harmonize_base`**: `L_WEIGHT` diturunkan dari 1,0 ke 0,75 dengan penalti hinge lembut (`0.12*d + 0.15*max(0, d-0.10)`), memberi ruang lebih besar untuk memilih bentuk tulang wajah terbaik sambil tetap menjaga kelas warna kulit agar tidak lintas ras ekstrem.
  - **Preferensi base bersih untuk foto klimis**: Penalti ringan (+0,004) bagi base berjenggot penuh/panjang (`donor_style.json`) saat foto tidak berjenggot.
- **Pemilihan Donor Rambut lebih akurat secara global & bebas cliff (`hairmatch.py`)**:
  - **Penghapusan cliff discontinuity pada zona kosong (`EMPTY_TAU = 50.0`)**: Sebelumnya, pada dahi terbuka atau sisi kosong, donor dengan 19 px rambut mendapat IoU `1,0` sementara 21 px langsung jatuh ke `0,0` (-0,33 skor total). Kini meluruh mulus secara eksponensial di atas 20 px.
  - **Bobot `look` adaptif (`LOOK_W = 0.30`)**: Bobot masker render-segmenter (`hair_look.jsonl`) dinaikkan dari 0,20 ke 0,30 dengan skala kepercayaan adaptif `min(look_area / max(mesh_area*0.4, 250), 1.0)` agar donor berambut biasa mendapat manfaat penuh kesamaan domain segmenter tanpa menghukum donor botak/cepak tipis (`nicola`).
  - **Konsistensi tipe & panjang rambut di SELURUH 9.336 donor (bukan hanya Top 40)**: Memanfaatkan `donor_style.json` dan `hair_type.json` secara global dengan probabilitas kontinu dari DINOv2 `photo_curly` dan `photo_straightness`, plus penalti 2 arah (foto rambut panjang terurai menghukum donor `bald`/`buzz`/`short` sebesar `LONG_LOOSE_PENALTY = 0.12`).
  - **Hasil uji**: Pada 16 foto uji, `hit@10` naik **7 → 8**, `MRR` naik **0,390 → 0,394–0,400** (`238282` melompat dari rank 30/465 → **6–10**, median rank turun drastis dari 77 → ~20); pada 8 foto Arema memperbaiki secara visual pilihan rambut `Julian Guevara` (keriting → lurus fade), `Luiz Gustavo` (keriting → lurus fade), `Pablo Oliviera` (gimbal → afro mekar `34102`), dan `4cb434e7` (bando pirang → panjang hitam tanpa bando `134859`). Mode manual (`dev/hair_manual_eval.py`): `hit@1 6/11`, `MRR 0,548`, **0 donor keriting di top 8**.
- **Deteksi Jenggot & Pemilihan Jenggot 3D sesuai kategori (`beard.py`, `beard3d.py`)**:
  - **Batas atas bonus grain (`beard.photo_beard`)**: Kontribusi grain dibatasi maksimal `+0,16` (`min(max(g-2, 0), 2.0)`) agar foto HD berpipi sangat halus (`16497807`) tidak menggelembungkan stubble tipis menjadi jenggot lebat.
  - **Perbaikan klasifikasi `is_goatee`**: Rahang yang lebih halus daripada pipi (`0 < jaw_grain < 1.0`) dengan kegelapan di bawah `0,85 * chin` kini dikenali sebagai bayangan rahang (goatee/kambing), bukan jenggot penuh — memperbaiki `238282.png` (`Kambing + kumis`) yang sebelumnya terbaca `jenggot`.
  - **Zona terpisah + konsistensi kategori 3D (`beard3d.rank`)**: Menggabungkan IoU global dengan IoU per zona (kumis, dagu, rahang) dan konsistensi kategori `donor_style.json`: goatee menghukum donor `full`/`long`, jenggot penuh menghukum `goatee`/`moustache`, dan jenggot non-lebat menghukum `long`. Memperbaiki `adrien-rabiot-beard` (`goatee 15814` → `full 118531`), `238282` (`full 106752` → `goatee 118304`), `16497807` (`full 108673` → `short 58955`), `simon graves` (`full 117366` → `NONE`), dan `Matheus Blade` (`short 179375` → `goatee 104940`).

### Perbaikan pembacaan dan penerapan tekstur (tekstur wajah lebih hidup & natural)
- **Harmonisasi warna kulit donor base ke foto (`texproj.harmonize_base`)**:
  - Paradigma sebelumnya: warna kulit foto dipaksa mengikuti donor base (`skin_match=100`, `base_color=70`) agar sambungan leher tidak bergaris, yang mengakibatkan warna asli foto hilang dan wajah tampak kusam, gelap, dan waxy (lilin).
  - Paradigma baru: tekstur donor base (leher, telinga, pelipis, kulit kepala) diselaraskan di ruang warna Lab mengikuti rona kulit asli foto (`texproj.harmonize_base`) sebelum proyeksi dilakukan, menjaga pori dan detail donor sambil menghilangkan garis batas sambungan kulit leher/telinga. Wajah kini mempertahankan 85–90% warna aslinya.
- **Nilai bawaan tekstur disempurnakan**:
  - `skin_match`: 15% (sebelumnya 100%) — warna kulit foto dipertahankan keasliannya tanpa tertelan warna donor base.
  - `base_color`: 10% (sebelumnya 70%) — mencegah donor base menimpa rona asli wajah dan pencahayaan foto.
  - `delight`: 20% (sebelumnya 51%) — mengurangi penghapusan cahaya berlebih yang sebelumnya menyebabkan bercak gelap (blotches) di sekitar lekukan wajah, mulut, dan mata.
  - `shrink`: 5% (sebelumnya 6%) — proyeksi foto mencakup oval wajah dengan lebih presisi.
- **Relight bayangan bebas distorsi warna (`texproj.relight`)**:
  - Perbaikan pada perataan bayangan: koreksi pencahayaan kini hanya menaikkan lightness `L` tanpa menukar kanal kroma `a*` dan `b*` secara horizontal (`u=0.5`), menghilangkan bercak asimetris oranye/cokelat di pipi dan samping hidung.
- **Penyelarasan kamera berbobot fitur wajah (`texproj.fit_camera`)**:
  - Landmark mata, hidung, dan mulut diberi bobot prioritas (3x) dalam fitting kamera afin, sehingga proyeksi tekstur pada fitur wajah utama pas hingga tingkat sub-milimeter.
- **Keamanan tipe data citra (`texproj.base_lowfreq`)**:
  - Konversi eksplisit `.astype(np.float32)` sebelum konversi ruang warna OpenCV untuk mencegah kesalahan `depth is 6 (CV_64F)`.

## 0.2.0-beta — 2026-11-24

Versi "v2 AI": bentuk wajah dari model kepala 3D (FLAME) dan kedalaman AI, rambut dan jenggot 3D dipilih dari foto
seperti foto dibaca, tato bawaan base dihapus, lengan & paha ikut. Dicek: audit kode, smoke test GUI, QC 4 putaran
pada 25 foto (16 set uji + 9 Arema) dengan nilai per face; 3 regresi dari QC pengguna diperbaiki sebelum rilis.

### Ringkasan untuk pengguna
- **Bentuk wajah lebih mirip foto**: model kepala 3D FLAME 2023 + pembacaan kedalaman AI (Depth Anything V2). Bisa
  dimatikan di tab 01 (*Pembacaan bentuk wajah*).
- **Rambut**: donor dibaca dari tampilannya seperti foto; pilihan manual **Jenis** (Lurus / Keriting) dan **Panjang**
  di tab 02 kini lebih berpengaruh (rambut panjang diikat / ke belakang); peringatan bila jenis rambut tidak pasti.
- **Jenggot 3D otomatis**: daftar *Kumis & jenggot 3D* terisi kandidat dari foto, yang pertama dipakai dan diwarnai
  ke jenggot foto.
- **Tinggi kepala** disamakan dengan foto untuk rambut tipis; slider *Tinggi kepala atas* sampai ±20 mm.
- **Tato leher bawaan base** dihapus; telinga tidak gepeng; bercak jenggot / garis rambut pucat berkurang.
- **Lengan & paha** selalu ikut, polos dan sewarna kulit (paha butuh Thighmod di game).
- Foto **tanpa wajah orang** (gambar / desain) ditolak dengan pesan jelas; foto cut-out transparan didukung.
- **Foto samping** kini hanya untuk menambal tekstur samping (konturnya terbukti memperburuk hasil).
- **Untuk pengguna yang update**: salin `library\`, `work\` dan `proyek\` dari versi lama, lalu klik **Bangun /
  perbarui library** sekali (tab 07): menambah warna rambut donor, *rambut donor seperti foto* (±1 jam) dan indeks
  jenggot 3D (±10 menit). Tanpa itu generate tetap jalan, hanya rambut / jenggot 3D memakai cara lama / tidak ada.
- Belum dicek di game: posisi iris, lengan & paha, jenggot 3D, tinggi kepala.

### QC sebelum rilis: 4 perbaikan dari lembar uji 27 foto
- QC pengguna (dibanding 0.1.7): mata kanan 6cb9ed81 menonjol. Bacaan kedalaman AI menarik satu mata 10,6 mm ke
  depan, yang lain 3,9 (tanpa AI: 0 / 2). Kini bila kedalaman AI menggeser mata lebih dari 6 mm atau kiri-kanan
  berbeda lebih dari 3 mm, bentuk wajah dibuat tanpa bacaan itu (`fit.eye_push`); dari 25 foto uji hanya 6cb9ed81.
- Masih di 6cb9ed81: penyamaan bukaan kelopak dengan foto (`fit.match_lids`) membuka mata kiri lebih lebar dari base,
  putih bola mata terlihat sekeliling iris - melotot. Kini kelopak hanya ditutup ke arah foto, tidak dibuka.
- Hapus bayangan dari bentuk 3D kini mati secara bawaan (slider tetap ada): di audit cahaya buatan lebih baik, tapi
  di foto nyata menambah bercak di samping mulut dan kulit lebih oranye dari 0.1.7 (Pablo Oliviera, 116934015).
- Foto tanpa wajah orang (gambar desain tato di folder Arema) tetap jalan dan menghasilkan kepala rusak: MediaPipe
  menemukan "wajah" di pola. Kini dicek bagian oval wajah yang benar-benar kulit wajah (`silhouette.face_share`:
  foto asli 0,92-1,00, gambar 0,00): generate berhenti dengan pesan jelas, tab 01 menandai foto itu.
- Bercak putih di dagu berjenggot (images (1)): hapus bayangan 3D (`delight_sh`) ikut menerangkan jenggot di
  proyeksi, langkah jenggot lalu membacanya sebagai kulit polos. Kini jenggot (`beard.photo_beard`) tidak ikut
  diterangkan; audit cahaya tetap 6,7 % (membedakan lewat gelap-terang saja merusaknya ke 14 %).
- Garis pucat / oranye di sekeliling garis rambut (Camarda, rambut foto cokelat terang di donor gelap): pewarnaan
  cat rambut kulit kepala +100 terang menerangkan tepi lembutnya (campuran helai dan kulit). Cat kulit kepala kini
  maks. +30 terang / saturasi (`hairmatch.SCALP_MAX`); kartu rambut tetap penuh.
- `dev/benchmark.py --render` kini memberi nilai per face (bentuk, warna kulit, warna rambut, ubun-ubun) dan memakai
  jenggot 3D otomatis seperti GUI.

### v2: tato leher bawaan base dihapus, bercak jenggot di pipi hilang
- Tato di leher tekstur base ikut terbawa ke hasil, karena foto hanya menempel wajah dan leher atas ("BLESSED" dari
  base 140018 di 635336, tulisan besar base 101455 di Julian Guevara). Kini sebelum foto ditempel
  (`beard.neck_ink`): di bawah garis rahang (di luar telinga, zona jenggot dan kerah), garis gelap tipis (8 px) dan
  tulisan tebal (24 px) ditambal dari kulit sekitarnya (push_pull), dua kali.
- Nicola: bercak abu-abu bertepi bertangga di pipi atas. beard.paint mengecat jenggot sampai pipi atas, preset
  jenggot menggantinya hanya di areanya sendiri - sisa cat di atasnya tertinggal. Kini di luar jangkauan preset yang
  tampil adalah tekstur sebelum cat (`beard.put_preset(..., under=)`). Julian dan Luiz (jenggot penuh) tidak berubah.
- `fit.py` kini mengimpor json di tingkat modul (make() dari luar CLI gagal: NameError).
- Uji di GUI (635336): "BLE" dari "BLESSED" masih ada - bagian atas tato masuk zona jenggot, yang dikecualikan;
  kini tidak (jenggot base sudah dihapus sebelumnya).
- Garis putih bertitik di bawah jenggot (635336): foto terpotong di tengah jenggot, baris terakhirnya (sisa latar,
  kerah kaos) ikut tertempel dan berhenti mendadak. Bobot foto kini memudar sebelum tepi gambar
  (`texproj.photo_mask`).
- Uji di GUI kedua: huruf teratas "B" masih ada. Garis rahang diambil dari oval wajah sampai ke dekat telinga, yang
  naik hampir tegak - dibaca per x, batasnya di dekat telinga jadi setinggi cuping. Kini rahang hanya dari sudut rahang
  ke sudut rahang (172-397); di belakangnya sampai garis cuping, dan pelindung telinga hanya di atas garis cuping.
- Foto cut-out (latar transparan) kini dimuat di atas latar terang (`landmarks.load_photo`): warna sampah di bawah
  piksel transparan (hijau di 635336) dulu ikut terbaca dan tertempel di leher.

### v2: tinggi kepala otomatis dari foto (rambut tipis)
- Bentuk tengkorak di atas alis dulu selalu milik base: Nicola (kepala lonjong, cepak) di base 104265 jadi bulat
  rendah (ubun-ubun 0,50 x lebar pipi, foto 0,60). Kini setelah face dibangun, render depannya dibaca seperti foto
  (segmenter rambut + kulit wajah) dan tinggi ubun-ubun di atas alis disamakan dengan foto lewat Tinggi kepala atas
  (`cache['head_auto']`), lalu dibangun sekali lagi (+-30 detik). Nicola +13,8 mm -> 0,575.
- Hanya bila rambut donor di ubun-ubun tipis (<= 6 mm: build dengan vs tanpa kartu rambut, `portrait.as_photo(...,
  cards=False)`): selebihnya beda ubun-ubun = volume rambut, bukan tengkorak (Rabiot terbaca -15,5 mm). 8 foto uji:
  dipakai Nicola +13,8, 635336 +10,8, Camarda +4,5; dilewati Betinho, Simon, 16497807, Cisse, Rabiot.
- Tinggi kepala kini diukur sebelum rambut disesuaikan ke siluet foto. Dulu sesudahnya: penyesuaian itu menaikkan
  jambul rambut untuk mengejar ubun-ubun foto di kepala yang terlalu pendek (segitiga di puncak, 635336), lalu
  terbaca sebagai volume rambut (11 mm) dan koreksinya dilewati. Kini 635336 +16,3 mm, rambut hanya turun 4,7 mm,
  puncak mulus; penyesuaian rambut juga hanya jalan sekali.
- Slider Tinggi kepala atas kini tambahan di atas nilai otomatis (sama dengan tampilan 3D GUI); rentang +-20 mm.
- Mesh wajah PES tidak mencakup seluruh tengkorak (atasnya sering head shell di model rambut), jadi diukur pada build.
- `portrait.as_photo` sempat terdefinisi dua kali (patch indeks rambut tertempel dua kali): dirapikan.

### v2: telinga tidak lagi gepeng di satu sisi (bentuk wajah FLAME)
- 635336: telinga kanan tipis / gepeng (kedalaman 32 -> 19 mm), yang kiri utuh. Dua sebab:
  - transfer bentuk FLAME meminjam gerakan dari bagian FLAME yang tidak dipegang foto (telinga, kulit kepala) untuk
    titik base di dekat telinga - geser 13-23 mm. Kini hanya dari wajah FLAME (12 mm dari landmark-nya), dan titik
    base tanpa pasangan di situ tidak ikut;
  - bacaan kedalaman AI di pipi / pelipis dekat siluet (landmark 34, 137, 227, 139) berbeda 10-19 mm kiri vs kanan
    pada foto frontal (juga Nicola, Simon, 16497807) dan mendorong satu pipi masuk 8 mm. Kedalaman AI kini hanya
    dipakai sampai 0,85 lebar setengah wajah dari garis tengah (`flame.DEPTH_EDGE`).
- Hasil: kedalaman telinga 30,3 mm (base 32,1); benchmark bentuk wajah 10 pasang 1,50 / 1,43 -> 1,49 / 1,42 mm.

### v2: rambut panjang diikat / ke belakang (pilihan manual)
- Dari depan, rambut panjang yang diikat / disisir ke belakang tampak pendek, jadi mode otomatis tetap tidak bisa
  tahu. Bila Panjang rambut dipilih "Panjang", rambut donor yang terurai di samping / bawah kini tidak dihitung salah
  (foto tidak memperlihatkannya: diikat, atau terpotong saat latar dihapus); hanya rambut samping yang memang terlihat
  di foto yang harus tertutup. 635336: donor berlabel #691 -> #98, 8 besar kini rambut panjang ke belakang.
- Bila Jenis rambut dipilih "Lurus", donor dengan helai di antara lurus dan keriting (kepang, gimbal: kelurusan
  0,62-0,68) ikut turun (batas 0,7, dulu 0,6). Foto rambut lurus di set uji: kepang / gimbal di 8 besar 5 -> 0, #1 tetap
  6 dari 11. Mode otomatis tidak berubah. Cek: `.venv/Scripts/python.exe dev/hair_manual_eval.py`.
- Rabiot masih jauh (#557): donor berlabelnya rambut terurai bervolume, fotonya rata ke belakang.

### v2: donor rambut juga dibaca seperti foto
- Baru indeks `hair_look.jsonl` (`.venv/Scripts/python.exe hairmatch.py looks library`, ±1 jam): tiap donor dirender
  dari depan berlatar terang (`portrait.as_photo`, bingkai lebih lebar agar rambut tinggi tidak terpotong) lalu rambutnya
  dibaca dengan segmenter yang sama dengan foto. Dulu siluet donor hanya dari geometri mesh, foto dari segmenter -
  dua ukuran berbeda.
- Skor siluet = 0,8 x mesh + 0,2 x render (`hairmatch.LOOK_W`). Set uji 17 foto: tepat #1 4 -> 5, MRR 0,25 -> 0,30
  (Betinho 165035: #7 -> #1). Turun: cisse #12 -> #47, nicola #21 -> #65. Bobot 0,3-0,5 sama #1-nya tapi lebih banyak
  yang turun; render saja (1,0) lebih buruk (#1 2 foto).
- Menu Library > bangun indeks kini juga menjalankan warna rambut donor, indeks rambut-seperti-foto dan jenggot 3D.
- Set uji: 3 label rambut tidak cocok dengan fotonya (`images (1).jpg` berlabel afro cepak padahal french crop tebal,
  `adi.jpg` berlabel panjang diikat padahal pendek disisir ke belakang, `116934015.png` berlabel potongan sedang
  berponi padahal sebahu bergelombang) - diganti donor yang cocok dari 40 kandidat teratas (bias ke ranking, dicatat
  di kolom catatan). Setelah itu: tepat #1 6 -> 8 dari 17, MRR 0,40 -> 0,47 (bobot 0 -> 0,2). Masih di luar 300
  besar: rambut panjang diikat / ke belakang (635336, Rabiot), cepak (Camarda), sedang disisir samping, twist.

### v2: jenggot 3D dipilih otomatis dari foto
- Baru `beard3d.py`: indeks sekali jalan (`.venv/Scripts/python.exe beard3d.py index library`, ±10 menit, 2430 dari
  9336 donor punya kumis / jenggot 3D) - per donor letak kartu jenggot & kumisnya, dan tampilan depannya dibaca dengan
  pendeteksi jenggot yang sama dengan foto (letak + seberapa tebal kumis / dagu / rahang). Ranking: kemiripan letak
  dan ketebalan; donor berjenggot untuk foto berkumis saja turun; skor < 0,2 = tidak ada donor yang mirip (kumis tebal
  Pablo Oliviera), jenggot 3D tidak dipasang.
- Tab 02 mengisi daftar Kumis & jenggot 3D dengan 8 teratas dan memilih yang pertama. Pilihan otomatis hanya mengambil
  kartu 3D-nya (jenggot lukis tetap dari foto) dan mewarnainya ke warna helai jenggot foto (sepertiga piksel jenggot
  tergelap). Pilih manual tetap mengambil kartu + jenggot lukis base itu.
- Kartu dari base jenggot kini tidak ikut terhapus oleh opsi "jenggot 3D dari donor rambut" (yang mati secara bawaan
  menghapus semua kartu jenggot, termasuk yang dipilih). CLI: `--beard auto` atau `--beard auto:<folder>`.
- Luiz Gustavo: jenggot penuh cokelat (base 132278), Julian Guevara: jenggot lebat (63560).

### v2: lengan & paha selalu ikut, polos dan sewarna kulit wajah
- Tekstur lengan (arm_bsm) dan paha (thigh_bsm) kini selalu ditulis ke folder face (dulu hanya bila ada tato
  dilukis di tab 04; selebihnya game memakai lengan bawaannya). Tato dari tab 04 tetap di atasnya.
- Dipilih yang benar-benar polos: dari 40 tekstur library terdekat warnanya, yang pertama tanpa coretan garis halus
  (`body.ink`: smiley di paha, tulisan "2002" lolos dari pemindaian lama); warnanya diukur di panel kulit saja
  (dulu ikut latar polos tekstur: lengan lebih pucat / merah dari wajah) lalu digeser ke kulit wajah.
- Paha butuh Thighmod di game (catatan lama: Garuda mengabaikan tekstur paha per pemain).

### v2: bayangan satu sisi dari foto tidak lagi jadi bercak oranye
- Arema: pita cokelat-oranye di sisi hidung & sudut dalam mata. Penyeimbang bayangan satu sisi (mirror_gain) hanya
  bekerja di "kulit polos", dan sayap hidung / sudut mata dikeluarkan dari situ - bayangan foto di sana tidak pernah
  diterangkan. Kini penyeimbang diteruskan ke area itu dari kulit sekitarnya (mode isi, seperti untuk jenggot), dan
  bagian yang diterangkan mengambil warna (a, b) dari sisi cermin yang terang - bayangan foto lebih merah dari kulit
  yang terang, diterangkan dengan warnanya sendiri ia jadi oranye.

### v2: peringatan bila jenis rambut di foto tidak terbaca pasti
- Audit Arema: Betinho (keriting bervolume) dapat donor cepak lurus. Pemisah rambut AI membaca rambut keritingnya
  rendah & tipis di latar terang, dan pembacaan keriting (AI 0,32, keselarasan helai 0,66) jatuh di zona tidak pasti
  - sama dengan beberapa foto lurus (0,64-0,66), jadi ambangnya tidak bisa digeser. Dicoba juga kekasaran garis tepi
  rambut dan kelembutan tepi: tidak memisahkan keriting dari lurus.
- Pilihan manual sudah bekerja: Jenis rambut Keriting + Panjang Sedang memberi donor keriting bervolume (59333,
  160235) di urutan teratas. Kini tab 02 menampilkan peringatan bila pembacaan tidak pasti (`hairmatch.photo_type`,
  `type_reading`), menyarankan memilih Jenis / Panjang rambut lalu BUAT FACE OTOMATIS lagi.

### v2: jenggot terang di kulit terang tidak lagi terbaca kambing; alis tidak ikut memerah
- Luiz Gustavo (jenggot penuh cokelat muda): rahang hanya sedikit lebih gelap dari pipi (skor 0,20), jadi terbaca
  kambing dan jenggot hanya di dagu. Kambing kini juga melihat kekasaran rahang (`beard.is_goatee`): rahang berserat
  (>= 1,6 x pipi) dan agak gelap (>= 0,15) = jenggot penuh. Set uji berlabel 16 foto: semua bacaan tetap sama.
- Alis kemerahan: penyesuaian warna kulit foto ke base (lebih merah muda) ikut menggeser warna alis / jenggot gelap.
  Geseran warna itu kini memudar untuk bagian yang jauh lebih gelap dari kulit (seperti kecerahannya sejak dulu).
  Luiz: kroma alis 19 -> 16 (foto 9); sisanya dari alis base.

### v2: foto berkumis saja tidak lagi dapat jenggot rahang
- Audit Arema (Pablo Oliviera, kumis saja): preset jenggot dipilih karena kumis terbaca, dan preset itu (100.png)
  berisi kumis + jenggot penuh - jenggot rahang terlukis di tekstur. Kini untuk foto tanpa jenggot, seperti untuk
  kambing, preset hanya mengisi area yang dilukis dari foto (kumis), sedikit dilebarkan (3x) agar kumis tetap setebal
  foto. Wajah berjenggot penuh tidak berubah.

### v2: mata tidak lagi melirik ke atas
- Audit Arema: Julian Guevara & Luiz Gustavo tampak melirik ke atas (putih mata di bawah iris). Bola mata game
  mengikuti rata-rata gerak kelopak, dan itu meninggalkan iris terlalu tinggi di celah kelopak baru (Luiz: posisi iris
  0,33 dari kelopak atas, foto 0,43). Kini posisi iris di foto dibaca (`landmarks.irises`, titik iris MediaPipe) dan
  tiap bola mata digeser naik / turun sampai irisnya setinggi itu di antara kelopak model (maks 3 mm,
  `facediff.iris_fix`). Lapisan eyeOcclusion kini ikut bergeser bersama bola mata (dulu ikut medan bentuk sendiri),
  jadi pratinjau dan game sama. Luiz 0,33 -> 0,40, Julian normal, Matheus 0,51 -> 0,46 (foto 0,39; batas 3 mm).
- Belum dicek di game sungguhan.

### v2: bukaan mata sama dengan foto, rambut cokelat tua ikut digelapkan
- Mata melotot (Arema): langkah baru `fit.match_lids` sesudah bentuk - render kepala, ukur celah kelopak / lebar tiap
  mata, geser kelopak atas & bawah mata itu sampai sama dengan foto (sampai 6 putaran). Arema: 0,386 / 0,376 ->
  0,333 / 0,337 (foto 0,333 / 0,342); kelopak atas kini menutup bagian atas iris seperti di foto.
  Mata yang di foto jauh lebih tertutup dari pasangannya (kedip) tidak ditiru: target minimal 0,75 x mata yang lebih
  terbuka.
- Audit 9 foto Arema (generate otomatis penuh, `work/audit_arema_1.jpg`, `_2.jpg`): kelopak pas di semua foto asli
  (selisih <= 0,01). Catatan untuk tahap berikut: mata tampak melirik ke atas di Julian Guevara & Luiz Gustavo (sudah
  ada sebelum langkah kelopak); rambut keriting / sebahu dapat donor pendek (Betinho, Arema); jenggot 3D donor rambut
  muncul pada foto berkumis saja (Pablo Oliviera); alis kemerahan & jenggot tipis (Luiz Gustavo); foto bukan orang
  (patung e4ae9124) tetap diproses.
- Rambut cokelat tua tetap cokelat pada foto berambut hitam (donor 181563, L 41): aturan "keduanya gelap, tak perlu
  diwarnai" kini hanya untuk donor netral (hitam / abu, chroma < 8).

### v2: pilih rambut donor manual lebih mudah
- Strip kandidat rambut di tab 02 kini 24 (dulu 8).
- **Pilih manual (rambut)**: daftar diurutkan dari yang paling mirip foto (300 teratas dari ranking), sisanya per
  ID - jadi filter kategori (mis. Panjang) langsung menampilkan rambut panjang yang paling cocok di atas.
- Rambut pilihan manual kini diwarnai mengikuti foto seperti kandidat otomatis (dulu warnanya sendiri: donor pirang
  tetap pirang).

### v2: warna rambut donor dibaca dari tampilannya, bukan dari tekstur
- Laporan Arema: rambut keluar pirang padahal foto hitam. Warna donor diukur dari median tekstur helai; untuk donor
  pirang 137158 itu terbaca gelap (L 32, yang terlihat 65 - tekstur penuh bagian gelap / akar), jadi pewarnaan ulang
  menganggap "sudah hitam" dan tidak mengubah apa-apa. Kini warnanya diukur dari render depan donor dengan dan tanpa
  kartu rambutnya, di atas alis (`hairmatch.visible_color`, `library/hair_color.jsonl`, dibangun dengan
  `.venv/Scripts/python.exe hairmatch.py colors library`; 9336 donor template, ±25 menit). Arema: rambut kini
  digelapkan penuh, hitam seperti foto. Pemilihan donor ikut memakai warna ini.
- Pemilihan donor rambut di set uji tetap hit@1 4/16 (MRR 0,263). Dicoba dan dibuang karena memburuk: bobot warna
  lebih besar (0,6-2,5) dan pembanding panjang rambut di sisi wajah (MRR 0,26 -> 0,17-0,22). Masalah utamanya
  siluet: 10 dari 16 foto donor yang dipilih manusia tidak masuk 60 besar.

### v2: tombol titik foto samping disembunyikan
- Dicoba pengguna (Ronaldo, 4 titik): profil tidak jauh lebih baik, tampak depan memburuk (mulut melebar, pipi
  berubah). Sejalan dengan uji: bentuk terbaik tetap dari foto depan + FLAME + AI kedalaman. Tombol **Tandai titik
  samping…** disembunyikan; foto samping kembali hanya untuk tekstur. Kodenya tetap (proyek yang sudah membawa
  titik masih memakainya).

### v2: kunci kamera foto samping dengan 3 titik
- Tombol baru **Tandai 3 titik samping…** di tab 01: pada foto samping 90° klik ujung hidung, sudut luar mata dan
  bawah dagu (`sidepoints.py`). Kamera foto samping (miring kepala, skala, letak) dihitung dari titik itu, bukan
  ditebak dari garis luarnya sendiri, dan foto itu kembali ikut membentuk profil - FLAME dicocokkan ke ketiga titik
  sebagai titik wajah dan ke garis profil lewat kamera itu. Tanpa titik, foto samping tetap hanya untuk tekstur.
- Ronaldo (foto samping dagu terangkat): selisih garis profil model vs foto dari dahi sampai dagu -1,2..+0,7 mm
  (dulu dengan kamera tebakan -1,9..-3,5 mm); batang hidung lurus dan dagu maju seperti foto.
- Titik disimpan per foto di proyek (`side_points`) dan dikirim ke fit.py lewat `--sidepts`.
- Urutan klik tidak lagi penting (laporan: dagu diklik kedua, mata ketiga -> kamera terputar, wajah hancur): dagu =
  titik terbawah, ujung hidung = yang paling maju ke arah wajah menghadap. Titik yang tidak masuk akal (kepala
  miring > 35°, atau segitiga ketiga titik tidak berbentuk wajah) diabaikan dengan WARNING di log; foto samping
  lalu hanya untuk tekstur. Catatan: titik mata sensitif - tengah mata vs sudut luar mengubah miring kepala ±6°.
- **Titik ke-4: depan lubang telinga.** Dengan 3 titik (hidung, mata, dagu) yang saling dekat, selisih klik wajar
  10-13 px memutar kepala 8-9° (Ronaldo: klik pengguna +3°, klik lain -5°; wajah jadi jelek). Telinga jauh dari
  hidung (~155 px): kini kedua set klik +2° / -2°, profil hampir sama. Titik telinga di base: vertex tragus FLAME
  (1203 / 427), lalu potongan telinga FLAME digeser menempel ke telinga base (FLAME hanya dicocokkan ke wajah,
  telinganya meleset 1-1,5 cm). Proyek lama dengan 3 titik tetap jalan (tanpa telinga).
- Uji berjawaban pasti (foto samping kepala miring 10°, klik = posisi asli ± 3 px): hanya 2 dari 8 render samping
  terbaca sebagai foto samping, jadi bukti masih tipis. Pasangan 1: garis tengah profil 1,10 -> 1,02 mm (foto depan
  saja -> 3 titik); pasangan 2: 1,47 -> 1,87 (lebih buruk, tapi lebih baik dari kamera tebakan 2,03). Bobot garis
  yang lebih ringan memperbaiki keduanya di uji ini (1,07 / 1,26) tapi profil foto asli Ronaldo meleset 2-5 mm,
  jadi bawaan memakai bobot penuh. Perlu lebih banyak uji di foto asli.

### v2: kulit gelap tidak lagi terbaca jenggot, cambang base tidak tertinggal
- Kulit gelap terbaca jenggot penuh (Matheus Blade: rahang bersih, skor 0,32 > 0,2): rahang yang lebih gelap dari
  pipinya karena bayangan dihitung jenggot. Kini skor tiap zona (kumis, dagu, rahang) dikali kekasaran teksturnya
  dibanding pipi - rambut berserat (0,72-2,2), bayangan halus (rahang Matheus 0,38). Matheus: rahang 0, kumis +
  kambing seperti foto. Set uji berlabel (16 foto): semua bacaan jenggot sama seperti sebelumnya.
- Jambang belang (Arema, base 122869 berjenggot lebat): batas telinga kemarin juga dipakai di bawah daun telinga,
  jadi jenggot rahang base di bawah telinga tidak dibersihkan. Batas itu kini hanya setinggi telinga (sampai daun
  telinga, 2 cm di bawah titik telinga); zona jenggot di sana 10 mm di depan telinga, foto mulai mewarnai 2 mm
  di belakangnya (dulu memudar 12 mm ke depan).
- Mata: diukur pada foto Matheus - pass kelopak membantu (bukaan 0,125 / 0,121 -> 0,118 / 0,113; foto 0,105 /
  0,102); sisa bukaan lebih lebar berasal dari base.

### v2: foto depan tidak lagi mewarnai telinga
- Laporan: bidang pucat bertepi tajam di bagian dalam / depan kedua telinga. Pemisah kulit AI menghitung telinga di
  foto sebagai kulit wajah, jadi foto depan ikut menempel ke telinga model, yang jarang di tempat yang sama
  (foto dengan latar putih: telinga terang). Aturan foto samping kini berlaku juga untuk foto depan / ¾: tidak
  ada foto yang mewarnai di belakang depan telinga (titik 234 / 454); telinga tetap tekstur base.
- Uji foto depan 10 pasang setelah pass kelopak & bibir: 1,50 / 1,43 mm (sebelumnya 1,47 / 1,43).
- Sisa bidang pucat halus di depan telinga kiri: zona jenggot (cambang) dibatasi 15 mm di belakang telinga yang
  paling dalam, jadi ia membersihkan cambang base sampai ke telinga sementara foto sudah berhenti di depannya -
  kulit polos tersisa. Kini zona jenggot dan foto berhenti di batas yang sama: depan telinga yang paling depan dari
  kedua titik telinga (bisa berbeda 7 mm; dengan titik yang lebih dalam foto mewarnai pinggir telinga kanan).

### v2: mulut sedikit terbuka ikut ditutup, mata tidak melotot di mode FLAME
- Laporan (foto Arema, senyum tipis dengan gigi terlihat): mulut tidak tertutup dan malah monyong. Celah bibir
  0,019 (jarak mata) di bawah batas "terbuka" 0,04, jadi hanya senyumnya yang dinetralkan - dan itu merenggangkan
  bibir sampai 0,052. Batas kini 0,015 (mulut tertutup ±0,001): foto itu ditutup, celah 0,004, gigi hilang.
- Mata melotot / tampak juling di mode FLAME: pass presisi titik wajah dilewati di mode itu, kelopak tetap selebar
  base (bukaan 0,39 vs foto 0,34). Kini pass itu jalan di mode FLAME untuk kelopak mata & bibir saja, dan
  kemajuannya diukur pada titik yang boleh bergerak (dulu semua titik: berhenti setelah 3 putaran). Arema: celah
  kelopak kanan / kiri 0,128 / 0,117 -> 0,124 / 0,111 (tanpa FLAME 0,114 / 0,108; foto 0,105 / 0,108 - base ini
  bermata besar).

### v2 Fase 4b: bagian dalam mulut tidak lagi berwarna kulit
- Di tekstur, pulau bagian dalam mulut (gelap di base) keluar berwarna kulit: ia masuk zona jenggot, dan
  beard.remove menganggap gelapnya jenggot lalu mengecatnya warna pipi - di game mulut yang terbuka (selebrasi,
  berteriak) tampak berisi kulit. Kini `texproj.mouth_inside` mencarinya di mesh (dari celah bibir, menjalar ke
  segitiga yang ada di belakang depan bibir dan tidak terlihat dari depan) dan mengeluarkannya dari zona jenggot.
  Dicek di 4 base; base yang bagian dalamnya menyatu dengan kepala (area terlalu luas) dibiarkan seperti dulu.
- LaMa (inpainting, Apache-2.0, 208 MB) sudah diunduh ke `dev/ai_models/lama/` (tidak ikut git / rilis) tapi belum
  dipakai: artefak yang terlihat di tekstur Ronaldo ternyata punya sebab yang bisa diperbaiki langsung.

### v2 Fase 4a: hapus bayangan dari bentuk 3D
- Slider baru **Hapus bayangan dari bentuk 3D (%)** (Penempelan foto, bawaan 100). Dari bentuk 3D wajah dan kamera
  foto, cahaya foto diperkirakan sebagai 9 koefisien spherical harmonics (dicocokkan ke terang kulit polos terhadap
  arah permukaan), lalu bayangan yang dibuat bentuk wajah dibagi keluar: sisi hidung, bawah alis, rahang yang
  menjauh dari cahaya. "Hapus bayangan foto" yang lama hanya meratakan perubahan terang yang sangat lebar.
- Uji berjawaban pasti `dev/delight_audit.py`: base dirender dengan cahaya keras (kiri / kanan / atas) dipakai
  sebagai foto, ditempel balik, dibandingkan dengan tekstur aslinya (6 base, sisa cahaya di kulit): tanpa 23,4%,
  cara lama 16,8%, **3D 6,7%** (3D + cara lama 6,9%). Bentuk di uji ini persis; di foto asli hasilnya lebih kecil.
- Hanya foto depan / ¾ (foto samping 90° tidak). Riset model AI (Fase 4): penghapus bayangan wajah terbuka
  terbaik (OpenDelight) GPL-3.0, Marigold IID berbasis Stable Diffusion (berat, CPU lambat), compphoto Intrinsic
  paten tertunda - karena itu cara 3D ini dulu; LaMa (Apache-2.0) disiapkan untuk mengisi area rusak (4b).

### v2: satu foto samping menambal kedua sisi, telinga kiri tidak tenggelam
- **Satu foto samping kini dicerminkan ke pipi seberang** (bila foto sisi itu tidak ada): pipi itu dulu ditarik dari
  foto depan yang melihatnya miring (bidang pucat melar di depan telinga). Kamera cermin = kamera foto samping
  dengan titik dicerminkan terhadap garis tengah wajah.
- **Telinga kiri tenggelam** (Ronaldo, dari bawah): titik kontur wajah MediaPipe (face oval) duduk di mana pun
  siluetnya di pandangan itu - di base titik kiri (454) 14 mm lebih ke belakang daripada kanan (234). FLAME base
  mengikutinya dan pipi di depan telinga kiri terdorong 10 mm ke depan. Kini FLAME pada base tidak memakai titik
  kontur (permukaannya dicocokkan langsung), dan kedalaman AI tidak dibaca di titik kontur (peta kedalaman di tepi
  wajah bercampur latar): dorongan dekat telinga kiri 10 -> 6 mm (kanan 3). Uji foto depan 10 pasang: 1,47 / 1,43
  mm (sebelumnya 1,44 / 1,43).

### v2: opsi pembacaan bentuk wajah di tab 01, tekstur foto samping tanpa alis ganda
- Kotak **Pembacaan bentuk wajah** di tab 01 FOTO: Kedalaman wajah dari AI, Bentuk wajah dari FLAME, Bentuk dari
  garis foto samping 90° - dipilih sebelum Generate (dulu di tab 03 Tekstur, baru terpakai saat TERAPKAN).
- Tekstur foto samping kini 2-4 cm menjauh dari mata & alis (foto lain: 1-2,4 cm): kameranya hanya ditebak, alis di
  foto samping jatuh di atas alis model (garis gelap kedua + bidang pucat di pelipis, Ronaldo). Pipi dekat telinga
  tetap dari foto samping (lebih tajam daripada tarikan foto depan).

### v2: foto samping 90° kini untuk tekstur saja (bawaan)
- Laporan (Ronaldo 2 foto, depan vs depan + samping): dengan foto samping hasilnya malah lebih jelek. Uji
  sepakat: FLAME foto depan saja 1,44 mm, + foto samping 1,55, + foto samping kepala miring 10° 1,67. Sebab: kamera
  foto samping (kemiringan kepala, skala, letak) harus ditebak dari garis luar itu sendiri, dan salah tebak (mis.
  dagu terangkat 11°) berubah jadi salah bentuk.
- Kini foto samping hanya memberi tekstur pipi / rahang dan dipakai Bandingkan; bentuknya dari foto depan (+ ¾).
  Opsi **Bentuk dari garis foto samping 90° (eksperimen)** di Penempelan foto untuk menyalakannya lagi.
- Tekstur foto samping tidak lagi diambil di pita tepi profil (batang hidung, bibir, dagu): tanpa pencocokan garis
  luar, hidung model sedikit melewati hidung foto dan latar putih foto ikut terambil (hidung putih).
- Arah lanjut agar foto samping bisa membentuk profil: kunci kameranya dari titik pasti di foto samping (sudut mata,
  lubang telinga, ujung hidung - diklik pengguna atau AI pendeteksi titik profil), bukan dari garis luar.

### v2: FLAME jadi bawaan, telinga bersih dari foto samping, banding lewat foto samping
- **Bentuk wajah dari FLAME kini bawaan aktif** (bila `models/flame/flame.npz` ada; tanpa file itu kembali ke cara
  lama dengan pesan di log). Uji baru dengan foto samping **kepala miring ±10°** (seperti foto samping Ronaldo,
  8 pasang, permukaan wajah / garis tengah): cara lama 1,82 / 2,26 mm, **FLAME 1,67 / 1,93**.
- **Telinga belang** (laporan Ronaldo 2 foto): tekstur foto samping menempel di telinga base, yang jarang di tempat
  yang sama. Foto samping kini hanya mewarnai wajah di depan telinga.
- **Tampilan "Bandingkan: tumpuk / berdampingan foto samping"** di viewport: model dilihat lewat kamera foto samping.
  Foto samping Ronaldo diambil dengan dagu terangkat ±11° dibanding foto depan (telinga & mata model jatuh tepat di
  foto pada −11°, meleset pada 0° / −5°); di tampilan tegak profil memang tampak beda dari foto itu, dari sudut foto
  samping ia menempel.
- Dicoba lalu dibuang (tidak terbukti di uji kepala miring): kamera samping FLAME dipakai juga oleh pass garis tepi
  base (1,65 → 1,67 mm, satu wajah jelas memburuk) dan garis bawah dagu ikut di FLAME (tanpa beda).

### v2 Fase 3b: bentuk wajah dari model kepala 3D FLAME (opsi, eksperimen)
- Opsi baru **Bentuk wajah dari model kepala 3D FLAME** (Penempelan foto; bawaan mati). Model kepala statistik
  FLAME 2023 Open (Max Planck, **CC-BY-4.0**: boleh dibagikan, juga komersial, dengan atribusi) disesuaikan ke titik
  wajah semua foto, kedalaman AI foto depan dan **garis tepi foto samping 90°**. Perubahan bentuknya (wajah foto
  dikurangi wajah base, keduanya di FLAME) lalu dipindah ke base secara rapat (±650 titik permukaan wajah, bukan
  hanya 468 titik wajah). Slider, GUI live, garis tepi dan foto ¾ tetap jalan seperti biasa.
- Kenapa: cara lama hanya menggeser base di 468 titik; di antara titik (batang & bawah hidung, bibir) bentuk base
  tetap, dan koreksi garis samping hanya menarik garis tengah (hidung paruh). FLAME selalu berbentuk wajah manusia,
  jadi hidung / dagu bergeser utuh dengan volumenya.
- Uji permukaan rapat (baru, jarak seluruh permukaan wajah ke jawaban, 10 pasang base): cara lama depan + AI
  1,62 mm (garis tengah profil 1,74); **FLAME 1,44 (1,43)**. Pass presisi titik wajah dilewati pada mode ini (ia
  memperburuk: 1,55). Dengan foto samping 90°: cara lama 1,69 (1,96), **FLAME 1,55 (1,63)**; dengan ¾ + samping:
  1,66 (1,87) vs 1,62 (1,63). Catatan jujur: di uji render ini foto samping belum membuat FLAME lebih baik dari foto
  depan saja (1,44) - satu pasang memburuk jelas (122040). Di foto asli Ronaldo garis samping jelas membantu: profil
  menempel ke garis foto dari dahi sampai dagu (`work/flame_profil.jpg`).
- File FLAME tidak ikut repo: unduh dari flame.is.tue.mpg.de (perlu akun), lalu
  `.venv/Scripts/python.exe dev/flame_convert.py FLAME2023Open.zip` -> `models/flame/flame.npz` (dibaca tanpa
  menjalankan kode pickle). `models/flame/mp_embed.npz` (letak 468 titik di FLAME) dibuat `dev/flame_embed.py`.
- Atribusi FLAME & Depth Anything V2 ditambahkan ke THIRD_PARTY_NOTICES; tooltip "Kedalaman wajah dari AI"
  diperbaiki (kini dipakai juga dengan foto ¾ / samping).

### v2 multi-foto: foto samping tidak lagi memipihkan hidung
- Laporan: tampak samping Ronaldo jelek - hidung tipis seperti paruh, bibir maju. Penyebab: garis luar foto samping
  dibandingkan per baris piksel ke arah mendatar saja. Di bagian yang garisnya hampir datar (bawah hidung, bawah bibir,
  bawah dagu) selisih mendatar itu sebenarnya selisih tinggi, dan dipakai utuh ia mendorong ujung hidung ~7 mm ke
  belakang (ujung hidung - pangkal hidung 11,8 → 3,2 mm).
- Kini selisih diambil tegak lurus garis luar foto (berlaku juga untuk foto ¾). Ronaldo: ujung hidung - pangkal 11,2 mm,
  ujung - cuping 19,1 mm (base 19,5); hidung kembali bervolume, bibir tidak lagi menonjol.
- Uji multi-foto (`dev/multiview_audit.py`, 10 pasang, galat kedalaman): + samping 5,22 → 5,18 mm; + ¾ + samping + AI
  3,41 → 3,38; + samping + AI 3,48 → 3,44; konfigurasi tanpa foto samping tetap (±0,02). Render uji tidak miring, jadi
  kesalahan lama lebih kecil di sana daripada di foto asli.
- Catatan: foto samping Ronaldo diambil dengan dagu terangkat ±10°; tampak samping lurus di viewport memang sedikit
  beda dari foto (dagu tampak lebih mundur), bentuknya sendiri mengikuti foto.

### v2 multi-foto: foto profil tidak lagi dianggap foto depan, AI kedalaman bawaan aktif
- Laporan (lembar 6 foto Ronaldo, hasil kacau): foto "90° kanan" terbaca sebagai foto **depan** - MediaPipe tetap
  memberi jaring wajah pada profil, tapi gepeng (telinga-ke-telinga 0,8 lebar mata; wajah depan ±1,6). Foto itu lalu
  ditempel ke tekstur dan ikut membentuk wajah seperti foto depan. Kini jaring seperti itu dibaca sebagai profil
  (garis luar saja); keenam foto lembar itu kini terbaca benar.
- Uji multi-foto berjawaban pasti (`dev/multiview_audit.py`: satu base sebagai "orang", dirender depan / ¾ 35° /
  samping 90°, base lain di-fit; 10 pasang, galat kedalaman 23 landmark profil): depan 5,12 mm; depan + ¾ 5,10 (foto ¾
  hampir tidak menambah kedalaman); + samping 5,22; **depan + AI 3,36; depan + ¾ + AI 3,27 (terbaik)**; + samping + AI
  3,41. Peredaman kedalaman foto ¾ bukan penyebabnya (tanpa peredaman 5,17).
- Karena itu **Kedalaman wajah dari AI kini bawaan aktif** dan juga dipakai bila ada foto ¾ / samping (dulu hanya satu
  foto). Ronaldo: profil hidung kini lurus & mancung seperti foto.
- Catatan: kalibrasi AI & uji sama-sama dari render base (hasil di foto asli bisa lebih rendah); foto samping 90°
  kadang memperburuk (1 dari 10 pasang) - belum diselidiki.

### v2 Fase 3: kedalaman wajah dari AI untuk satu foto depan (opsi, eksperimen)
- Satu foto depan tidak membawa kedalaman (mancung hidung, dahi, dagu dari samping ikut base). Opsi baru tab 03 →
  Tekstur → Penempelan foto: **Kedalaman wajah dari AI (satu foto depan)**, bawaan mati. Model **Depth Anything V2
  Small** (Apache-2.0, ONNX di CPU, ±0,4 detik; `depthface.py`) membaca kedalaman relatif wajah; kalibrasi ridge pada
  bentuk 2D landmark + bacaan model, dilatih pada kedalaman asli 300 base Konami (`dev/depth_audit.py`,
  `dev/depth_calib.py`, `models/depth/calib.npz`), mengubahnya menjadi kedalaman 430 landmark dalam meter; 80%-nya
  dipakai sebagai bentuk z. Tidak dipakai bila ada foto ¾ / samping (kedalamannya dari foto itu).
- Uji silang pada 300 base (render depan, 21 landmark profil): galat kedalaman 3,72 mm (bentuk rata-rata) → bentuk 2D
  saja 3,23 mm → model AI saja 3,04 mm → **2D + AI 2,99 mm (20%)**. Keluaran model tanpa kalibrasi justru memperburuk
  (6,95 mm).
- 4 foto uji: perubahan halus tanpa artefak; ujung hidung adi -3,2 mm, rabiot +6,1 mm (hidungnya memang mancung).
- Bobot model (99 MB) tidak masuk git: `dev/get_depth_model.py` mengunduhnya; ikut dibundel di rilis (models\).

### v2 rambut dari foto: mode cangkang (cara PK)
- Opsi tab 03 → Rambut kini daftar pilihan: **Mati (rambut donor)** (bawaan), **Cangkang mengikuti foto (cara PK)**,
  **Tanam ulang helai (lanjutan, eksperimen)**.
- Cangkang (`hairgen.shell`): tanpa kartu helai; head shell donor (lapisan rambut yang dicat dari tekstur wajah)
  diangkat dari kulit kepala setebal rambut di foto (paling sedikit 5 mm di bagian berambut, paling banyak 3 cm, tepi
  garis rambut memudar), sehingga siluet mengikuti foto seperti helm rambut PK. Kumis & jenggot 3D tetap.
- Dicek di viewport GL: cisse (volume sesuai foto), 238282, camarda — tanpa papan / serpihan. Donor yang head shell-nya
  kosong (semua titik di satu tempat, mis. 63677) otomatis tetap memakai rambut donor.
- Perbaikan sampingan: pemeriksaan "helai terlalu ditarik" tidak lagi gagal bila semua kartu tersembunyi.

### v2 rambut dari foto: helai mengikuti arah helai di tekstur (tanpa "papan")
- Laporan: di 3D GUI rambut dari foto tampak sebagai papan / serpihan, padahal render preview rapi. Penyebab: arah
  panjang tiap kartu diambil dari bentuk 3D-nya; pada kartu pendek (quad 4 titik, kebanyakan di bahan 44943 & 156823)
  sisi panjangnya sering melintang helai di atlas, jadi ditaruh mengikuti sisiran ia tampil sebagai papan ujung helai
  (terlihat jelas di viewport yang memakai alpha-test). Kini arah kartu = arah v di atlas teksturnya. Kartu yang
  hanya bisa lurus (≤ 3 baris titik) paling panjang 3 cm.
- Dicek dengan tangkapan viewport GL sungguhan (bukan hanya render preview): cisse (Keriting) & 238282 jauh lebih
  rapi; sisa beberapa serpihan kecil di tepi siluet.

### v2 rambut dari foto: tanpa duri & serpihan, jenis rambut pilihan menentukan bahan
- Audit build pengguna (160545 cisse, 153143 diego, 162670 mamadou): helai "duri" berdiri di atas kepala dan
  "serpihan" di pelipis. Penyebab: helai ditaruh sampai setebal siluet rambut foto (cisse 2 cm) - beberapa ratus helai
  tersebar di cangkang setebal itu tampak satu per satu melayang; helai yang dipendekkan di garis rambut tetap selebar
  12 mm. Kini helai paling tinggi 8 mm di atas kulit kepala dan lebarnya ≤ 0,6 × panjangnya.
- Cisse di GUI mendapat bahan lurus: skor AI keriting foto yang sama naik-turun di sekitar ambang (0,56-0,73). Kini
  kandidat rambut foto ikut memilih (≥ 3 dari 5 keriting), dan **Jenis rambut** di tab 02 (Lurus / Keriting) kini juga
  dikirim ke generate & ganti rambut, menentukan bahan helai.
- Diego (kepang panjang) memakai helai donor (rambut panjang tidak ditanam ulang); garis kulit kepala di antara kepang
  berasal dari donor 178372. Mamadou 162670 di `work` dibuat tanpa opsi ini (hair_gen 0 di fitcache).
- Dicek: cisse (Keriting) dan 238282 tanpa duri / serpihan dari depan, ¾ dan belakang.

### v2 Fase 2: bahan keriting pilihan (44943), rambut panjang tetap donor
- Bahan helai keriting diganti ke **44943** (afro pendek padat, dipilih dari 16 kandidat hitam netral di library;
  tersimpan sebagai pilihan tangan di `library\hairgen_pool.json`). Cisse kini afro pendek, bukan twist.
- Rambut panjang (kepang, gimbal, sebahu) — ≥ 3 dari 5 kandidat rambut foto berkategori panjang — tetap memakai helai
  donor, seperti cepak / botak: penanaman helai pendek di kulit kepala membuatnya jadi rambut pendek (p270039).

### v2 Fase 2, tahap 2 (eksperimen): bahan helai netral + cat ke warna foto, arah sisiran
- Bahan helai tidak lagi dari donor terpilih: satu donor **hitam netral** dengan helai terbanyak per jenis (lurus /
  keriting, dari skor AI foto > 0,6) dipilih sekali dari library dan disimpan di `library\hairgen_pool.json` (bisa
  diganti tangan: `{"straight": {"path": ...}, "curly": {...}}`). Warnanya dari foto lewat **cat (Warna pilihan)**
  yang diskalakan dengan kecerahan bahan (recolor hitam ke cokelat / pirang hanya menghasilkan abu-abu); rambut sangat
  gelap tanpa rona (biru dari cahaya).
- Cepak / botak bila ≥ 3 dari 5 kandidat rambut foto bercategory cepak / botak: helai donor dibiarkan (dulu diukur dari
  siluet mesh, yang 0 bila tengkorak base lebih besar dari siluet foto - rambut sisir belakang ikut dianggap cepak).
  Tebal minimum 5 mm (rambut menempel rata di kepala).
- **Arah sisiran** (tab 03 → Rambut, di bawah opsi): otomatis (menjauh dari ubun-ubun), ke belakang, ke depan,
  belah kiri / kanan.
- Helai dibuat rata ke kepala: tebal kartu dibatasi, lebarnya maks 12 mm (helai keriting yang terpelintir dulu
  berduri).
- Hasil 6 foto uji (vs donor): camarda, 635336 lebih bagus; rabiot (sisir belakang) bentuk lebih mirip, warna
  sedikit abu; adi & nicola setara; cisse (keriting pendek) bahan keriting terpilih berupa twist, kurang mirip.
- Dicoba & dibuang: bahan dipilih per warna terdekat (gaya ikut donornya: kepang, helai sedikit).

### v2 Fase 2, tahap 1 (eksperimen): rambut 3D ditanam ulang dari foto
- Opsi baru tab 03 → Rambut → **Rambut 3D dari foto (v2, eksperimen)**, bawaan mati (`hairgen.py`). Helai donor dipakai
  hanya sebagai bahan; semuanya ditanam ulang di kulit kepala bangunan: di bagian yang berambut di foto (kamera foto
  + segmentasi rambut; bagian yang tak terlihat = berambut sampai tengkuk, tidak di telinga), setebal siluet rambut di
  foto, mengarah menjauh dari ubun-ubun dan membungkus kepala; kartu yang "melompat" saat dibungkus disembunyikan;
  kumis & jenggot 3D tetap.
- Bahan otomatis: bila donor terpilih punya < 100 helai (donor cepak hanya punya shell, sebagian hanya potongan
  besar), dipakai kandidat rambut foto berikutnya yang punya, dengan penyamaan warnanya sendiri. Bila siluet rambut
  < 4 mm (cepak), helai donor dibiarkan.
- Hasil 6 foto uji: bagus untuk rambut pendek yang garis rambutnya jelas (adi, 635336), setara pada cepak; lebih
  jelek pada keriting pendek gelap (cisse: berduri di belakang), rambut disisir ke belakang (rabiot: tebal terbaca
  0 karena tengkorak base lebih besar dari siluet foto) dan bila tekstur helai bahan berbeda warna (nicola). Karena
  itu masih eksperimen dan tidak dipakai bawaan.

### v2 Fase 1: Generate Massal, daftar Excel / CSV, cek kualitas foto
- Arah baru (branch `v2-ai`; versi lama dibekukan di branch `v1-classic`, tag `v1-classic-final`).
- **Generate massal** (tab 02 → *Generate massal (banyak pemain)…*): satu foto depan per pemain, Nama & Face ID
  diketik atau dari **daftar Excel (.xlsx) / CSV / TXT** (kolom nama + Face ID, juga "ID Players.txt" Garuda) yang
  dicocokkan otomatis dengan nama file foto (`Brenner_ref.png` → Brenner). Tiap baris: generate otomatis (base &
  rambut terbaik), preview, disimpan sebagai **proyek** (tombol *Buka* membukanya di jendela utama untuk diedit);
  opsi *Export + pasang ke game* langsung. Baris yang gagal (mis. tanpa wajah) ditandai, sisanya tetap jalan; ID ganda
  ditolak; bertanya dulu bila ID sudah punya hasil di `work`.
- **Cek kualitas foto utama** (tab 01): ⚠ di daftar foto dan status bar bila wajah terlalu kecil (< 80 px antar sudut
  mata), buram, cahaya tidak rata (satu pipi > 20% lebih gelap) atau kepala tidak menghadap lurus — ambang dari 16 foto
  uji (yang hasilnya paling jelek adalah yang kena tanda ini).
- `roster.py` (Excel dibaca dengan pustaka standar, tanpa openpyxl; XML dengan DOCTYPE ditolak), `batch.py`; proyek
  ditulis lewat satu fungsi bersama (`gui.write_project_files`); fitcache kini mencatat donor rambut (`hair_dir`).
- Diuji: 3 baris lewat pipeline nyata (adi, cisse, gambar tanpa wajah) dari CSV → 2 selesai + proyek (base 151931 /
  rambut 63677, base 153575 / rambut 102682), 1 gagal "no face found" tanpa menghentikan lainnya, 48 detik; proyek
  batch dibuka di jendela utama dengan base & rambutnya. Swa-uji `python roster.py`; smoke test 15/15.

### Sculpt kepala + penyempurnaan sculpt
- **Sub-tab baru tab 03 → Sculpt** (panel sculpt dipindah dari tab Rambut). Sasaran baru **Kepala (kulit wajah, leher,
  kulit kepala)**: kuas menggerakkan kulit; semua yang menempel ikut — rambut, kumis & jenggot 3D, bulu mata, garis
  mata, lapisan eyeOcclusion, bola mata sendiri dan head shell mengikuti titik kulit terdekatnya, bola mata game
  (face_diff) ikut rata-rata lapisan eyeOcclusion-nya. Di 3D bagian kecil ikut langsung saat menyeret, rambut &
  janggut menyusul saat tombol dilepas.
- Kuas baru **Tekan / tarik (Draw)**: mendorong area keluar searah rata-rata normalnya (Shift = masuk) — cocok untuk
  membentuk kepala (Inflate mendorong tiap titik ke arah normalnya sendiri: menggembung).
- Kuas di kulit hanya mengenai permukaan yang menghadap kamera (bukan sisi belakang hidung / pipi).
- **Redo** (tombol dan Ctrl+Y), **Reset sasaran ini** (mis. hanya sculpt kepala) di samping **Reset semua sculpt**.
- Sculpt yang belum di-TERAPKAN kini terdeteksi sebagai perubahan: Export / Pasang ke game menerapkannya dulu (dulu
  file yang terpasang bisa tanpa goresan terakhir).
- Saat TERAPKAN, sculpt kepala dipasang paling akhir (setelah rambut, janggut, bola mata sendiri) dan dicatat di
  sculptbuilt, jadi 3D hanya menampilkan goresan baru di atasnya.
- Diuji: build nyata (adi, base 151931, rambut 63677) dengan sculpt hidung +5 mm & ubun-ubun +6 mm → kulit bergeser
  persis, rambut ikut naik (maks 6 mm), sisanya diam; setelah TERAPKAN tidak ada sculpt "belum diterapkan"; satu
  goresan baru terdeteksi. Logika viewport dicek tanpa layar (dorongan ubun-ubun tidak menggeser mata / janggut yang
  terlihat). Smoke test 14/14 (termasuk sasaran kepala, Draw, reset per sasaran, redo).

### Ujung atas cambang tanpa gerigi "sisir"
- Laporan (face 185200, foto bercambang tebal): tepi cambang di depan telinga bergerigi seperti sisir. Penyebab:
  strip cambang yang dilukis (`beard.paint`) naik sampai sedikit di bawah tinggi mata dan berhenti dalam 1 cm; di tepi
  atas itu helai stubble selebar setengah texel digambar berbaris rapat. Kini strip memudar selama 2,5 cm dan di
  ujung atasnya (tempat bertemu rambut kepala) tidak lagi digambar helai tunggal: cambang menipis halus ke rambut.
  Janggut di rahang, dagu dan kumis tidak berubah.
- Dicek: face 185200 dengan rambut 107317 dan 60893 (gerigi hilang di keduanya); 16 foto uji tanpa error, hanya
  wajah berjanggut yang sedikit berubah di ujung cambang.

### Wajah berjanggut: tanpa bercak gelap di pelipis, tanpa pita pucat bergerigi di pipi
- **Bercak gelap di samping mata** (185200, rambut 107317): bukan dari donor, melainkan rambut cambang **base** yang
  tertinggal di celah 12 mm. Penghapus cambang base berhenti 1,2 cm di bawah tinggi mata, sedangkan zona pindah
  rambut wajah berjanggut baru mulai di tinggi mata; di atas celah itu kulit donor yang terang membuat sisanya
  tampak sebagai gumpalan. Kini penghapus cambang base naik sampai tinggi mata, di luar sudut mata saja (kelopak
  tidak tersentuh). Ditemukan dengan profil zona per baris; empat percobaan sebelumnya di sisi donor tidak berefek.
- **Pita pucat bergerigi di pipi** (185200 dengan base janggut 100135): bila base janggut dipilih, janggut lukisan foto
  dulu tetap dilukis lalu dibersihkan oleh tekstur janggut base; pembersihan mengikuti tepi bergeriginya dan
  meninggalkan pita lebih pucat. Kini lukisan foto tidak dipakai bila base janggut dipilih (laporannya tetap dipakai
  untuk cambang / status berjanggut).
- Dicek: 185200 dengan rambut 107317, 60893, 61142 (3D depan / ¾); 16 foto uji tanpa error, perubahan kecil di area
  cambang base saja. Sisa: bekas janggut foto yang dibersihkan bisa sedikit lebih terang di pipi bawah.

### Warna kumis & jenggot 3D terpisah dari kumis & jenggot yang dicat
- Laporan uji di game: slider warna kumis & jenggot mewarnai kumis/jenggot 3D **dan** yang dicat di tekstur wajah
  sekaligus. Kini dipisah seperti rambut (helai 3D vs cat di kulit kepala): tab 03 → Rambut punya **Warna kumis &
  jenggot 3D (helai)** dan **Warna kumis & jenggot cat (tekstur)**, masing-masing dengan kecerahan, saturasi, hue,
  kontras, uban dan warna pilihan; viewport 3D mengikuti keduanya.
- Diuji (adi + janggut donor 131945): hijau di set 3D mengubah hanya tekstur kartu janggut, tekstur wajah & rambut
  tidak berubah sama sekali; hijau di set cat mengubah hanya area janggut di tekstur wajah (8% texel), kartu 3D tidak.
- Proyek / pengaturan lama: nilai warna kumis & jenggot yang tersimpan kini hanya berlaku untuk yang dicat; atur set 3D
  sekali lagi bila kumis/jenggot 3D-nya dulu diwarnai.

### Uji di game: bola mata sendiri di 3 bentuk mata
- Dicek dengan iris berwarna: base 142547 (mata menonjol, dulu melotot), 140018 (bukaan sempit), 151931 (bukaan lebar)
  — iris penuh berwarna, di tengah, kelopak atas menutup sedikit; dari samping tidak keluar / tenggelam. Slider bentuk
  kumis & jenggot 3D (donor 131945) bagus di game.

## 0.1.7-beta — 2026-11-18

Perbaikan dan fitur proyek: face bisa disimpan dan dibuka lagi untuk diedit, slider leher tidak lagi menghilangkan 3D,
slider dan generate tahan terhadap landmark yang meleset dari mesh base. Dicek di aplikasi, smoke test GUI dan 16 foto
uji.

### Ringkasan untuk pengguna
- **Simpan proyek / Buka proyek…** (tab 01): face disimpan ke `proyek\<Nama> (<ID>)` (foto, pilihan, slider, warna,
  editan tekstur) dan dibuka lagi untuk diedit. **Tiap export otomatis disimpan** sebagai proyek.
- **Slider Besar / kecil leher** tidak lagi membuat model 3D hilang; bagian depan leher kini ikut bergerak.
- Slider kepala, telinga dan **Besar mata** tidak lagi rusak di base yang sebagian landmark-nya meleset.
- Generate tidak lagi berhenti dengan pesan *beard landmarks missed the base mesh*.
- Untuk pengguna yang update: salin `library\`, `work\` dan `proyek\` dari versi lama.

### Landmark yang meleset dari mesh tidak lagi merusak slider atau menghentikan generate
- Dari 11 build di `work`, 10 punya landmark yang tidak mengenai mesh base (NaN; terutama garis luar wajah: 288, 58,
  361). Audit baru `dev/landmark_drop_audit.py`: di build lengkap (160545) tiap landmark dihilangkan satu per satu,
  lalu 124 ujung slider dijalankan. Ditemukan:
  - telinga 234 / 454 hilang → 6 slider kepala (Lebar wajah, Lebar sudut rahang, Tinggi & Lebar kepala, Telinga,
    Leher) jadi NaN = 3D hilang; bawah hidung 2 hilang → slider Telinga NaN;
  - satu titik kelopak hilang → **Besar mata** melompat sampai ±31 mm (landmark hilang dihitung sebagai titik 0).
- Perbaikan di kode bersama (`shape.py`): fungsi slider menerima landmark hilang sebagai NaN (diabaikan di rata-rata /
  lebar); pusat & lebar wajah dari telinga yang ada + garis tengah wajah, bila keduanya hilang dari garis rahang;
  tinggi bawah hidung dari titik di sebelahnya. Audit ulang: tak ada slider yang NaN atau melompat untuk landmark mana
  pun. Pada 6 build nyata semua 124 ujung slider identik dengan sebelumnya.
- Generate: landmark janggut yang meleset (telinga, bibir luar, pipi, sudut mata, hidung, dagu) dulu **menghentikan
  generate** (`beard landmarks missed the base mesh`). Kini landmark yang meleset diperkirakan dari 8 tetangga
  terdekat untuk zona janggut / rambut dan mata (median 1–2 mm, sampai ±2 cm di garis luar wajah; solver bentuk tetap
  tidak memakainya), dan kedalaman telinga untuk pin leher / batas outline memakai telinga yang ada. Diuji: generate
  dengan 4 landmark dihilangkan (234, 61, 33, 288) — versi lama berhenti, versi baru jadi dan hampir sama dengan
  generate normal.

### Slider Besar / kecil leher tidak lagi menghilangkan 3D
- Laporan: menggeser **Besar / kecil leher** membuat model 3D hilang. Penyebab: di sebagian build, landmark sudut rahang
  dekat cuping telinga (58 / 288) tidak mengenai mesh (NaN); tinggi cuping dihitung dari keduanya saja, jadi seluruh
  leher bergeser NaN (2026 vertex di build 10) dan mesh tidak tergambar. Kini memakai titik sudut rahang lain bila
  keduanya hilang.
- Sekalian: landmark garis rahang yang hilang dulu dianggap titik (0, 0, 0), jadi garis rahang "jatuh" di tengah dan
  strip depan leher (±1 cm dari garis tengah) tidak ikut membesar / mengecil (build 60447, 88889: landmark 288 hilang).
  Kini landmark yang hilang dibuang. Build tanpa landmark hilang (100117) tidak berubah sama sekali.
- Dicek: semua slider bentuk & kepala di ujung rentang pada build 10 — tak ada lagi yang menghasilkan NaN.

### Simpan & buka proyek face (edit lagi setelah export)
- Tab 01: **Simpan proyek** dan **Buka proyek…**. Proyek = folder `proyek\<Nama> (<ID>)\` berisi file `work` milik ID
  itu (build, fitcache, editan tekstur & tato, sculpt, preview), salinan semua fotonya, dan keadaan GUI (pilihan base /
  rambut / janggut beserta daftar ranking, jenis & panjang rambut, semua slider bentuk & rambut, opsi tekstur & warna).
- **Tiap export otomatis disimpan** sebagai proyek, jadi face yang ternyata masih salah di game bisa dibuka lagi,
  diperbaiki, lalu di-export ulang. Simpan ulang dengan nama & ID yang sama menimpa proyek itu (salinan lama baru
  dihapus setelah salinan baru lengkap).
- Membuka proyek mengembalikan filenya ke `work` (bertanya dulu bila ID itu sudah punya hasil di sana), foto dibaca
  dari folder proyek, lalu 3D, preview dan editor tekstur tampil seperti saat disimpan. Perubahan slider yang belum
  diterapkan tetap terdeteksi dan diterapkan saat export.
- Keamanan: `prehair_<id>.pkl` (pickle) tidak ikut proyek, dan pickle dari folder proyek tidak pernah dibuka; fitcache
  dibaca tanpa pickle. Akibatnya ganti rambut pertama setelah membuka proyek berupa generate penuh (bukan ganti cepat).
- Diuji: smoke test simpan → buka (14 cek), dan build nyata 100117 disimpan, `work` dikosongkan, dibuka lagi (3D,
  editor 1024², preview, slider kembali; tanpa error).
- Untuk pengguna yang update: salin juga folder `proyek\` dari versi lama.

## 0.1.6-beta — 2026-11-18

Perbaikan dari uji di game 0.1.5: iris berwarna penuh lewat bola mata sendiri, slider bentuk wajah, rambut & janggut
yang menggerakkan area (bukan garis sempit), hue di atas warna pilihan rambut. Dicek di aplikasi, 16 foto uji, dan di
game (mata, warna rambut).

### Ringkasan untuk pengguna
- **Bola mata sendiri** (tab 03 → Tekstur → Warna mata): iris berwarna penuh di game. Ukuran & posisi mengikuti mata
  tiap wajah (tidak melotot di mata sipit, tidak melirik ke bawah); mata menatap lurus, tidak ikut melirik.
- **Slider bentuk wajah** menggerakkan seluruh area di sekitarnya (mis. hidung pesek: seluruh hidung mundur, bukan
  hanya garis tengah). **Lebar wajah** & **Lebar sudut rahang** kini jelas terasa.
- **Slider rambut & janggut** menggerakkan seluruh rambut, juga rambut pendek dan janggut tipis (poni, panjang samping,
  samping ke depan, volume, janggut).
- **Hue / kecerahan / saturasi rambut** tetap bekerja saat **Warna pilihan** aktif.
- Diketahui: tato kaki (`thigh_bsm`) tampil di Football Life 2027 tetapi tidak di Garuda PES 2026 — Garuda tidak
  memuat tekstur maupun model paha per pemain dari folder face (dicek di game, termasuk tato kaki asli face Enzo).

### Slider rambut & janggut menggerakkan seluruh rambut, bukan sepertiganya
- Ujung helai dulu diukur sampai 2 cm dari kulit kepala, jadi rambut pendek (tebal < 1 cm) hanya bergerak ~sepertiga.
  Kini diukur dari tebal rambut itu sendiri: akar tetap diam, lapisan luar bergerak penuh.
- Poni, panjang belakang dan panjang samping kini juga menggerakkan lapisan luar rambut yang tinggi di kepala (dulu
  hanya bagian bawah). Zona samping dimulai dari pelipis, bukan di luar lebar kepala.
- Volume & janggut panjang: bobot dihitung per jenis (janggut / kumis) dari lapisan luarnya sendiri, bukan 12 mm tetap.
  Janggut tipis dan stubble kini ikut bergerak penuh.
- Batas agar tidak jadi duri tetap ada: volume / atas paling jauh setinggi rambut itu dari kulit kepala (kasus cisse
  dicek ulang, bersih).
- Audit (`dev/hair_slider_audit.py`): Poni maksimal 10 → 34 mm; Panjang samping 11 → 40 mm; Samping ke depan 7 → 20 mm
  (0,2 → 2,3% helai); Volume 12,7 → 20,1% helai > 1 mm; Belakang 4,5 → 8,4%; Janggut volume / panjang 10 → 30% vertex
  di atas separuh jarak.

### Slider bentuk menggerakkan area, bukan garis sempit
- Tiap slider bentuk dulu hanya menggeser titik landmark-nya sendiri; semua landmark lain tetap di posisi fit foto dan
  "memaku" mesh, jadi hasilnya parit / benjolan sempit (Mancung hidung −10: hanya garis tengah hidung yang mundur).
- Kini gerakan slider juga dibawa ke landmark di sekitarnya: penuh sampai separuh radius, lalu memudar halus. Radius per
  kelompok (Dahi 24 mm, Alis 10, Hidung 16, Pipi 24, Rahang & dagu 26, Mata 6, Mulut 6); slider presisi (kelopak, garis
  bibir, besar & bukaan mata, puncak alis, seluruh dagu) tetap tepat di titiknya. Kontur mata & bibir tidak pernah
  ikut terseret slider kelompok lain (dicek: tak ada slider yang membuka / menutup mata atau mulut).
- Audit (`dev/slider_audit.py`, build cisse): vertex yang bergerak > 1 mm — Mancung hidung 30 → 117, Pangkal hidung
  23 → 64, Ujung hidung 42 → 101, Pipi tembam 53 → 224, Tulang pipi 37 → 71, Lebar rahang 64 → 106.
- **Lebar wajah** dan **Lebar sudut rahang** kini medan geser langsung (seperti Lebar kepala atas): landmark-nya di tepi
  wajah dekat titik pin belakang telinga, jadi dulu hanya ~3 dari 5 mm pada strip tipis. Sekarang penuh di depan telinga,
  memudar ke belakang dan ke tengah (mata, hidung, mulut diam); Lebar wajah dari alis sampai sudut rahang (telinga ikut),
  Lebar sudut rahang di sekitar ketinggian sudut rahang. Vertex > 1 mm: 6 → 342 dan 6 → 68.

### Hue & slider warna rambut bekerja di atas Warna pilihan
- Dengan **Warna pilihan** aktif (kekuatan 100%), slider Hue / Kecerahan / Saturasi / Kontras tidak berpengaruh: cat
  diterapkan paling akhir dan menimpanya. Kini cat diterapkan dulu, slider bekerja di atas warnanya (hijau + hue +120 →
  ungu), di tekstur maupun viewport 3D.

### Bola mata sendiri (warna iris penuh di game)
- Di tab 03 → Tekstur → Warna mata: **Bola mata sendiri**. Face membawa bola mata sendiri seperti face patch (sekitar
  300 di library memakainya), sehingga seluruh iris memakai Warna iris pilihan. Tanpa opsi ini game memakai bola matanya
  sendiri: hanya pinggiran iris yang ikut warna, tengahnya dari data pemain (Edit).
- Cara kerja: mesh bola mata diambil dari face library yang punya mata sendiri (101028 diutamakan, disimpan di
  `library/own_eye_donor.json`); pupil ditaruh di tengah bukaan mata hasil fit, sedalam permukaan mata game
  (rata-rata garis kelopak + 4 mm, dikalibrasi dari 7 mata); bola mata game didorong 6 cm ke dalam kepala lewat
  face_diff.bin seperti face patch; tekstur mata disalin sebagai `own_eye*.ftex` dan irisnya diwarnai.
- Dicek di game (60447): iris merah penuh, pupil di tengah, dari samping sejajar kelopak seperti face Konami.
- Ukuran mengikuti mata: bola mata donor dibuat untuk bukaan ~32 mm; di base bermata sempit (142547: 26 mm) bola
  mata ukuran penuh menembus kelopak, jadi mata tampak melotot keluar di game dan di 3D. Kini bola mata diperkecil
  sesuai lebar bukaan kelopak hasil fit (paling kecil 70%). Lalu dimundurkan seperlunya, paling jauh 4 mm, sampai
  1,2 mm di belakang kulit sekeliling bukaan. Pengecekannya memakai permukaan mesh mata sungguhan (kornea ikut) dan
  titik di seluruh segitiga kulit, bukan hanya vertex.
  - 142547: skala 0,79, mundur 3,2 mm.
  - 151931 dan 126063: skala 0,87–0,94, mundur 2,2–4 mm.
- Pupil 1 mm di atas tengah kontur kelopak. Dulu iris duduk di kelopak bawah dengan putih di atasnya (sampai 1,4 mm),
  jadi di game mata tampak melihat ke bawah. Kini kelopak atas menutup sedikit bagian atas iris, seperti mata yang
  menatap lurus.
- Batasan: mata menatap lurus (terikat ke tulang kepala), tidak ikut melirik saat animasi — sama seperti face patch.
- Bawaan mati; ikut generate, ganti rambut cepat dan export.


## 0.1.5-beta — 2026-11-18

Perbaikan dari uji di game 0.1.4: warna rambut & mata benar-benar sampai ke game, cat rambut warna bebas, lubang
hidung, "tanduk" dahi, bercak pelipis. Dicek di aplikasi dan 16 foto uji; warna rambut & tekstur mata dicek di game.

### Ringkasan untuk pengguna
- **Export / Pasang ke game menerapkan dulu** perubahan tab 03 (warna rambut, iris, slider) yang belum diterapkan.
- **Warna rambut pilihan** (cat rambut) di tab 03 → Rambut: rambut gelap bisa jadi warna apa pun.
- **Warna iris**: memilih warna langsung menaikkan kekuatannya (dulu 0% → tidak tertulis).
- **Lubang hidung** pas dengan bentuk 3D (tanpa bercak pucat di bawah hidung).
- Base dengan **"tanduk" di dahi** turun di ranking dan diberi tanda ⚠ di daftar base.
- **Bercak pucat di pelipis** dari pemerataan bayangan hilang.
- Diketahui: bagian tengah iris di game tetap diwarnai game sendiri (sedang diuji dengan tekstur mata bercincin).

### Base dengan "tanduk" di dahi tidak lagi diutamakan
- Beberapa base dibuat untuk jambul tinggi: sudut atas mesh wajahnya menonjol keluar dan terlihat sebagai "tanduk" di
  atas rambut donor yang lebih tipis (camarda, base 161913). Tonjolan diukur per base (titik 4,5 cm+ di atas mata yang
  menonjol dari tetangganya; median library 3,5 mm, 161913 7,0 mm) dan disimpan di `library/forehead_horn.json`.
  Base > 6,3 mm (±5% teratas) turun sedikit di ranking dan diberi tanda **⚠ dahi menonjol** di daftar Base face.
- 16 foto uji: hanya camarda (161913 → 161890) dan 6cb9ed81 (133068 → 160164) berganti base; keduanya tampak lebih
  mirip foto. Perataan mesh otomatis dicoba dan dibatalkan (membuka lubang di sambungan wajah–kulit kepala).
- Bercak pucat di pelipis (camarda di base 161890) diperbaiki: pemerataan bayangan kini hanya di kulit yang benar-benar
  tertutup foto (cakupan ≥ 35%, penuh dari 60%); di tepi, rambut gelap base yang masih terlihat di bawah lapisan foto
  tipis terbaca "kulit teduh" lalu dicerahkan. Selisih bayangan kiri-kanan 16 foto: 1,01 → 1,11 (tepi tidak lagi
  disentuh); janggut tidak berubah.

### Lubang hidung pas dengan 3D
- Sisi bawah hidung tidak terlihat dari foto depan: lubang hidung foto jatuh bergeser dari lubang 3D dan kulit pucat base
  terlihat sebagai bercak "V" di bawah hidung (juga di game). Kini area itu (segitiga mesh yang menghadap ke bawah di
  antara sayap hidung) memakai cat lubang hidung base — dibuat untuk mesh-nya sendiri — dalam warna kulit foto di
  sekitarnya, tepi lembut. Dipasang paling akhir (janggut tidak tersentuh). 16 foto uji dicek, tanpa bercak baru.

### Warna rambut pilihan (cat rambut)
- Di tab 03 → Rambut, tiap set warna (rambut 3D, cat kulit kepala, alis, kumis & jenggot) kini punya **Warna pilihan**
  + **Kekuatan warna pilihan (%)**. Slider lama hanya mengalikan warna helai sendiri, jadi rambut gelap tidak bisa jadi
  terang / merah (Kecerahan +100 dan Saturasi +80 tetap maroon). Warna pilihan mengecat helai ke warna itu, dengan detail
  terang-gelap helai tetap (seperti cat rambut); langsung terlihat di 3D, ditulis ke tekstur saat TERAPKAN / export.
- Memilih warna saat kekuatannya 0% langsung menaikkannya ke 100%. Kandidat rambut baru tidak menghapus warna pilihan.
- Dicek: helai cokelat (96/72/59) → merah (223/26/25) di tekstur build; tampil sama di viewport.

### Warna rambut & iris benar-benar sampai ke game
- **Export / Pasang ke game kini menerapkan dulu** perubahan tab 03 yang belum diterapkan (warna rambut, warna iris,
  kecerahan, slider). Dulu perubahan itu hanya tampil di 3D; tanpa klik TERAPKAN, export memasang file lama sehingga
  warna rambut / mata di game tidak berubah. Bila hanya warna yang berubah, lewat jalur cepat (beberapa detik).
- **Memilih warna / preset iris** kini menaikkan *Kekuatan warna iris* ke 100% bila masih 0% — dulu warna terpilih
  tidak ditulis sama sekali (mata tetap biru / warna base).
- Dicek di pipeline: tekstur rambut & mata di folder face berubah (iris 65/64/56 → 45/108/178 untuk biru). Belum dicek
  di game.

## 0.1.4-beta — 2026-11-17

Checkpoint setelah perbaikan bayangan wajah, mata, warna kulit dan pemilihan rambut. Dicek di aplikasi dan 16 foto
uji, **belum di game**: cek mata (bentuk kelopak) dan rambut di game sebelum memakai banyak face.

### Ringkasan untuk pengguna
- **Bayangan wajah satu sisi diratakan**, pipi & pelipis bersih, janggut tidak lagi tebal sebelah.
- **Mata**: kelopak mengikuti bukaan mata di foto (dulu terlalu lebar / mengantuk); preview, viewport 3D dan miniface
  menu kini menampilkan bola mata.
- **Warna kulit**: base dipilih dari warna kulit wajah yang sebenarnya (kulit gelap mengkilap tidak lagi dapat base
  terang).
- **Rambut**: tidak melayang dan tidak berduri; strip **8 kandidat rambut** di tab 02 (klik = langsung terpasang,
  ~11 detik); warna rambut otomatis mengikuti foto; pilihan **Panjang rambut** dan **Jenis rambut** yang tegas;
  rambut keriting dikenali model AI kecil (CPU); kepang dihitung keriting; rambut diikat ke belakang tidak lagi
  dipilih untuk foto rambut pendek.
- **Face baru tidak membawa pengaturan face sebelumnya** (slider & warna direset saat BUAT FACE OTOMATIS).
- Tab 03 *Bandingkan: berdampingan* menampilkan foto lagi (dulu tekstur UV).
- Library lama: klik **Bangun / perbarui library** sekali.

### Belum dicek (sebelum rilis berikutnya)
- Semua perubahan di bawah belum dicoba di game (hanya GUI dan uji 16 foto).
- Foto yang jambangnya naik tinggi di atas mata: bagian atas jambang kini tertutup fade donor (zona pelipis setinggi mata).
- Janggut yang memang tidak simetris di foto aslinya ikut dibuat rata kiri-kanan.
- Pencerahan bayangan hanya untuk base ber-UV template; base lain tetap seperti 0.1.3.
- Siluet rambut versi 4: generate penuh untuk nicola, cisse, 238282 dengan donor yang baru terpilih belum dilihat;
  donor berjanggut kini lebih sering menang (janggut 3D-nya tetap dibuang kecuali dipertahankan).

### Pilih rambut lebih cepat & tepat
- **Strip kandidat rambut** di tab 02: 8 donor teratas sebagai gambar; satu klik langsung memasang rambut itu.
- **Ganti rambut cepat**: bila base, foto, bentuk wajah dan pengaturan tekstur sama dengan generate terakhir, hanya
  langkah rambut yang diulang (wajah, tekstur & janggut dipakai lagi): ~11 detik, bukan ~25+. Hasilnya identik dengan
  generate penuh (diuji byte per byte). Berlaku juga untuk "Generate ulang" bila yang berubah hanya rambut / warnanya.
- **Warna rambut ikut foto otomatis**: tiap kandidat membawa nilai slider Kecerahan / Saturasi / Hue (rambut 3D dan
  cat kulit kepala) yang membuat warna helainya sama dengan rambut di foto; terisi saat kandidat dipilih (tetap bisa
  diubah di tab 03). Karena itu warna kini lebih ringan di ranking (0,5 → 0,3): bentuk lebih menentukan.
- **Kepang / cornrow dihitung keriting** (kategori donor versi 7): foto rambut lurus tidak lagi mendapat kepang (adi).
- Benchmark rambut MRR 0,259 → 0,278; simon kini 140881 (#1, pirang seperti foto), adi rambut lurus pendek.

### Warna kulit foto dibaca dari seluruh kulit wajah (238282)
- Warna kulit foto (untuk memilih base) dulu diambil dari 4 titik pipi; pada kulit gelap yang mengkilap titik itu kena
  kilap (238282: terbaca L 128, kulit sebenarnya 62) sehingga terpilih base berkulit terang — hasilnya pucat dan
  tampak turun dibanding versi lama. Kini median kulit wajah tanpa janggut / alis / mata / bibir; garis terang foto →
  base dikalibrasi ulang (62 → 70, 198 → 141). 238282 kini base gelap (L 67); 16 foto uji dicek, lainnya tetap.

### Rambut pendek tidak lagi berduri
- Efek samping perbaikan rambut melayang: akar kini tertahan, tapi penyesuaian rambut otomatis (Jambul / Volume +10
  untuk foto yang rambutnya jauh lebih tebal, mis. cisse) menarik ujung helai pendek ke atas jadi duri / jambul
  runcing. Kini helai hanya tumbuh menjauh dari kulit setinggi separuh jaraknya ke kulit, dan bila ada sisi kartu
  rambut yang memanjang > 25% kekuatan slider otomatis dikurangi (cisse: 10 / 10 → 3,4 / 3,4). Rambut yang memang
  tebal / panjang tidak terpengaruh (16 foto uji dicek).

### Rambut keriting dikenali AI
- **Jenis rambut: Otomatis** kini dibantu model AI kecil (DINOv2-small, int8, 24 MB, jalan di CPU ~0,2 detik per
  foto, tanpa GPU): rambut foto saja (wajah & latar dibuang) dibaca, lalu classifier yang dilatih dari donor library
  sendiri menilai keriting / kepang / gimbal. Bila yakin (≥ 0,6) donor lurus turun seperti memilih Keriting; bila tidak,
  pembacaan lama (keselarasan helai) tetap dipakai. Tanpa model / onnxruntime: seperti sebelumnya.
- Set uji: 4 dari 5 foto keriting terbaca (cisse, 238282, 701961, p270039; pembacaan lama hanya yakin pada cisse),
  tidak ada foto lurus yang salah terbaca. Benchmark rambut MRR 0,251 → 0,259 (238282: 14 → 5). images (1) tetap
  tidak terbaca: pilih Keriting.
- Rilis berikutnya membawa ONNX Runtime (MIT) dan model DINOv2 (Apache-2.0) — tercantum di THIRD_PARTY_NOTICES.
- Prototipe pembanding penuh dengan AI (CLIP / DINOv2 menggantikan siluet) tidak lebih akurat dari siluet: tidak dipakai.

### Bukaan mata sesuai foto; base dengan warna kulit yang lebih pas
- Fit membaca landmark dari render kepala (base dan tiap putaran presisi) dengan MediaPipe; render itu tanpa bola mata,
  rongga gelap terbaca sipit (base 161913: 0,22), lalu fit membuka kelopak lebih lebar dari foto. Render fit kini
  memakai bola mata pengganti juga. Bukaan kelopak (celah / lebar mata), foto → target: camarda 0,30 → 0,31 (dulu
  0,37); cisse 0,29 → 0,31; 635336 0,26 → 0,26. Mengubah bentuk area mata semua face; 16 foto uji dicek di lembar render.
- Pemilihan base: terang kulit kini dihitung penuh (dulu bobot 0,3, dari masa terang kulit foto masih dipakai; kini
  warna & terang kulit hasil dari base). Terang foto → base lewat garis lurus (kulit tergelap 101 → 75, terpucat
  206 → 141) menggantikan selisih tetap 65 yang hanya pas untuk foto terang. 16 foto: selisih terang base-foto rata-rata
  11,2 → ~3, skor bentuk 72 → 69. cisse kini base lebih gelap yang pas (L 77), 116934015 base pucat (L 143).

### Mata hidup di preview & miniface menu
- Bola mata digambar oleh game (tidak ada di file face), jadi preview, viewport 3D dan **miniface menu (Render
  sistem 3D)** dulu menampilkan rongga mata gelap: wajah tampak mengantuk / mata mati, juga di menu game.
  Kini ada bola mata pengganti (putih, iris cokelat tua, pupil) per mata, dipusatkan pada lapisan eyeOcclusion wajah
  itu sendiri, bagian depannya tepat di belakang lapisan tersebut. Tidak ditulis ke file face; di game tetap bola mata
  game (dan warna iris dari tab 04).

### Pengaturan face sebelumnya tidak terbawa ke face baru
- BUAT FACE OTOMATIS kini mereset slider bentuk & rambut dan warna rambut / kulit kepala / alis / janggut / mata /
  kecerahan ke bawaan. Dulu nilai dari face sebelumnya ikut ke setiap face baru (temuan: `hair_y` −3 dan
  `hair_contrast` −21 di tiga generate "tanpa perubahan manual"; rambut camarda jadi abu-abu gelap). Pengaturan proses
  (hapus bayangan, warna base, janggut) tetap.

### Rambut 3D tidak lagi melayang di atas kulit kepala
- Slider rambut (otomatis dari foto, maupun Jambul / Volume di tab 03) dulu menganggap kepala sebuah bola: di ubun-ubun
  akar rambut pendek terhitung "ujung", jadi seluruh rambut terangkat (cisse: rambut naik ~2 cm dari kepala).
  Kini jarak kulit kepala diukur per arah dari mesh kulit, dan akar (< 3 mm dari kulit) tidak bergeser.
- Jarak median rambut atas ke kulit kepala: cisse 20,1 → 7,6 mm, 16497807 20,3 → 13,6, simon 8,0 → 1,7;
  rambut panjang / sedang (116934015, 6cb9ed81) tampak sama.
- Rambut foto yang jauh lebih tebal dari donor (afro) kini tidak dikejar dengan mengangkat rambut: pilih donor lebih
  tebal atau naikkan Volume di tab 03.

### Rambut diikat ke belakang tidak lagi terpilih untuk foto rambut pendek; tab 03 berdampingan
- Donor dengan ekor kuda / sanggul kini berkategori panjang (donor_style versi 6: helai terendah di belakang telinga
  < 0,045 m di atas dagu); 152749 (simon graves: dari depan pendek, di belakang diikat) tadinya "pendek".
- Mode Otomatis: bila rambut samping di foto berhenti di sekitar mata (tidak menggantung), donor panjang turun.
  Rambut panjang yang diikat di foto tetap butuh **Panjang rambut: Panjang**. simon graves: 2214 / 140881 di atas.
- Benchmark rambut (daftar simon tanpa 152749): otomatis MRR 0,251, dengan petunjuk 0,271.
- Tab 03 *Bandingkan: berdampingan* menampilkan tekstur UV di tempat foto: unit tekstur OpenGL tertinggal di 1 saat
  foto digambar. Diperbaiki.

### Pemilihan rambut: panjang & jenis yang bisa dipegang
- **Panjang rambut** baru di tab 02 (Otomatis / Pendek / Sedang / Panjang): rambut panjang yang diikat atau disisir ke
  belakang terlihat pendek dari depan; bila dipilih, donor dengan panjang lain turun di ranking (semua donor, bukan
  hanya 40 teratas). CLI: `--hairlen short|medium|long`.
- **Jenis rambut** kini tegas: Keriting = donor berkategori keriting / kepang / gimbal saja di depan (dulu donor
  "setengah keriting" seperti 159640 lolos); Lurus kebalikannya. Koreksi kategori di picker ikut dipakai.
- Kategori panjang donor diperbaiki (donor_style versi 5): diukur dari helai 3D terendah di samping kepala untuk semua
  donor. Dulu donor berkumis / berjanggut 3D hanya diukur di depan telinga, jadi rambut panjang yang jatuh di belakang
  telinga terbaca pendek (118178). 13 donor dari set uji kini benar semua; donor panjang 293 → 745 (dengan versi 6).
  **Bangun / perbarui library** akan mengelompokkan ulang donor sekali.
- Benchmark rambut: otomatis tetap MRR 0,282; dengan pilihan Jenis & Panjang dari label (`dev/benchmark.py --hints`)
  0,302. images (1) + Keriting: 4 teratas keriting pendek. Rambut panjang terurai pilihan manusia untuk foto rambut
  diikat (adi, 635336, rabiot) masih kalah dari donor panjang lain (gimbal panjang / diikat).

### Pipi & pelipis bersih
- Bercak tipis berbatas di pipi (pencerahan bayangan berhenti di garis tajam tempat langkah janggut menyentuh kulit)
  hilang: pencerahan kini hanya mengikuti kulit foto dengan tepi lembut. Selisih kulit kiri-kanan 16 foto: 1,12 → 1,01.
- Pelipis wajah berjanggut: rambut pelipis gelap dari foto tidak lagi tertinggal sebagai bercak di samping fade
  donor yang lebih terang; zona pindah rambut mulai setinggi mata (dulu 1,2 cm di atasnya), jambang di bawahnya tetap.

### Janggut tidak lagi tebal sebelah
- Bentuk & gelap janggut dari foto dibaca dengan cahaya yang sudah diratakan (simetri wajah, ikut menutupi area
  janggut): di sisi yang teduh janggut terbaca lebih padat dan lebih lebar.
- Di area yang terlihat foto di kedua sisi, tebal janggut kiri & kanan dirata-ratakan (janggut hampir selalu simetris).
- Janggut penuh kembali memakai pembacaan pipi yang lama (bagian janggut yang lebih tipis di pipi ikut terbaca, tanpa
  bercak pucat dekat sudut mulut); pembacaan ketat hanya untuk jenggot kambing.
- images (1): selisih janggut kiri-kanan 10,3% → 4,8% (6fc5371: 7,8%); preset tetap 089. Alat Janggut di tab 04 tidak berubah.

### Siluet rambut donor tanpa janggut 3D
- Indeks siluet rambut (`library/hair_index.jsonl`, versi 4) tidak lagi menghitung kartu kumis / janggut 3D donor
  sebagai rambut: donor berjanggut dulu membawa cincin di dagu ke siluetnya, sedangkan rambut di foto tidak pernah
  termasuk janggut, jadi donor itu selalu kalah. Kartu janggut donor memang dibuang saat generate (kecuali dipertahankan).
- **Bangun / perbarui library** akan mengindeks ulang semua donor sekali (versi indeks naik).
- Benchmark rambut 16 foto: MRR 0,334 → 0,282 (nicola 1 → 4, cisse 4 → 5, 238282 11 → 15; sebagian kunci jawaban
  berasal dari usulan ranker lama). Donor pilihan untuk images (1) tetap jauh (siluetnya memang lebih pendek tanpa
  poni; foto terbaca lurus 0,86 — pakai **Jenis rambut: Keriting**).

### Bayangan wajah satu sisi diratakan
- Foto dengan cahaya dari samping (pipi / sisi hidung gelap sebelah) kini diratakan memakai simetri wajah: pada base
  ber-UV template, terang kulit tiap titik dibandingkan dengan cerminannya, sisi yang gelap diangkat ke sisi yang
  terang (hanya mencerahkan, detail kulit tetap). Kekuatannya ikut *Hapus bayangan foto* (bawaan 51% = penuh).
- Dipasang paling akhir dan hanya di kulit foto yang masih utuh: janggut (preset, panduan gelap, ketebalan), rambut
  dan kulit kepala tidak tersentuh, pilihan preset janggut sama dengan 0.1.3.
- Uji 16 foto (`dev/shadow_check.py`, selisih terang kiri-kanan kulit, Lab L): rata-rata 2,75 → 1,16;
  16497807 5,26 → 2,25, simon graves 5,28 → 1,99, images (1) 5,05 → 1,65.
- Percobaan yang dibatalkan: statistik kulit baru untuk delight / tone / warna base (tidak menurunkan bayangan, dan
  menggeser pilihan preset janggut: images (1) jadi tipis berbercak di pipi).

## 0.1.3-beta — 2026-11-17

Checkpoint setelah audit: kulit lebih bersih, jenggot dari preset library, sculpt rambut 3D, kategori donor,
dan alat uji. Belum dicek menyeluruh di game; rilis sebagai titik simpan sebelum perbaikan bayangan wajah & rambut.

### Ringkasan untuk pengguna
- **Tekstur kulit lebih bersih**: warna & gradasi kulit skala besar dari base (*Kekuatan warna base*, 70%), hapus
  bayangan foto bawaan 51%; tanpa sisa garis rambut base di dahi; tepi rambut lukisan halus.
- **Jenggot otomatis dari preset library**: bentuk & gelap dari foto, helai dari tekstur Konami; jambang, kumis + dagu
  (kambing) terbaca; tab 04 punya alat **Janggut (preset)**. Base jenggot 3D (tab 02) kini juga membawa tekstur jenggotnya.
- **Rambut**: pilihan **Jenis rambut** (tab 02), rambut panjang ke belakang lebih terbaca, filter **kategori donor** di
  picker manual (botak / cepak / pendek / sedang / panjang / keriting, dan jenis jenggot 3D), slider **Pelipis maju &
  turun**, tinggi & volume rambut otomatis mengikuti foto.
- **Sculpt rambut 3D** (tab 03 → Rambut): geser, haluskan, kembungkan; simetri; titik terlihat; Ctrl+Z.
- **Bentuk**: pencocokan presisi (selisih titik wajah ±0,4–0,5 mm).
- **Keandalan**: error di GUI tidak lagi hilang diam-diam (`work\gui_errors.log`); tekstur rusak (mis. wajah biru) ditolak.
- Terima kasih kepada **plople_** atas riset dan ekstensi komunitasnya.

### Untuk pengguna versi sebelumnya
- Salin **`library\` dan `work\` saja** (bukan `gui_settings.json`), lalu klik **Bangun / perbarui library** sekali:
  langkah baru membuat kategori donor dan preset jenggot (beberapa menit, sekali saja).
- Warna kulit pemain yang dibuat ulang bisa sedikit bergeser karena bawaan baru (warna base 70%, hapus bayangan 51%);
  untuk tampilan lama, setel keduanya ke 0 di tab 03.

### Detail

- **Pemilihan rambut (Tahap 2 audit), dinilai dengan set uji 16 foto**:
  - Pilihan baru **Jenis rambut** di tab 02 (*Otomatis* / *Lurus, bergelombang* / *Keriting, kepang, gimbal*) untuk
    foto yang jenis rambutnya terbaca salah; ranking lalu mendahulukan donor jenis itu (`fit.py rank ... --hairtype`).
    Contoh: foto gimbal 701961 dengan *Keriting* → donor gimbal 157041 di posisi 1.
  - Foto dianggap berambut lurus hanya bila keselarasan helainya > 0,75 (dulu 0,65): rambut gimbal / keriting yang
    terbaca 0,66 tidak lagi menurunkan donor keriting. Benchmark: MRR 0,274 → 0,334, hit@1 4 → 5 dari 16; uji
    leave-one-out (`dev	une_rank.py`) memberi angka sama, jadi bukan hasil menyetel ke 16 foto ini.
  - Catatan: bobot zona siluet dan warna diuji (384 kombinasi) dan hampir tidak berpengaruh; untuk separuh foto,
    donor pilihan manusia ada di luar 60 besar dengan setelan apa pun. Siluet saja tidak cukup; langkah berikutnya
    kategori donor (panjang / gaya).
- **Kategori donor di picker manual** (ide dari plople_; `donorstyle.py`): picker rambut punya filter *Botak / Cepak
  / Pendek / Sedang / Panjang / Keriting, kepang, gimbal*, picker kumis & jenggot 3D punya *Tanpa jenggot 3D / Kumis
  / Kambing / Jenggot pendek / penuh / panjang*, dengan jumlah per kategori dan tombol **Koreksi kategori…**
  (tersimpan di `library\donor_style_overrides.json`). Panjang rambut dari siluet tampak depan (bila base punya
  jenggot 3D: dari helai rambut di samping/depan, karena kartu jenggot ikut ke siluet); cepak dari tebal helai di atas
  kulit kepala; keriting dari keselarasan helai. Perkiraan: dicek pada sampel render, ±8 dari 10 tepat (mullet dan
  rambut sedang yang baru menutup telinga paling sering meleset). Dibuat otomatis oleh **Bangun / perbarui library**
  (langkah baru, juga membuat preset jenggot); library 9.384 donor: pendek 8.220, sedang 366, panjang 293,
  botak 361, cepak 144.
- **Base kumis & jenggot 3D kini juga membawa tekstur jenggotnya** (ide dari plople_): dulu memilih base jenggot
  di tab 02 hanya memindah kartu 3D; tekstur jenggot tetap dari foto / preset otomatis. Kini jenggot di tekstur
  base itu dipotong seperti preset tab 04 dan ditempel (warna mengikuti kulit, alpha ikut), menggantikan preset
  otomatis. Hanya bila base wajah dan base jenggot sama-sama ber-UV template. Uji: fotoku + base jenggot 100135 →
  jenggot penuh berbentuk milik 100135 (dulu tetap kumis + dagu dari foto).
- **Sculpt rambut 3D lebih lengkap (Tahap 3 audit)** (laporan: titik yang bisa digerakkan sebaiknya ditampilkan):
  - Titik yang bisa digerakkan tampil biru; yang kena kuas pink (sisi simetri oranye), dihitung ulang saat kursor
    bergerak, jadi terlihat persis apa yang akan bergeser.
  - Kuas: *Geser (Grab)*, *Haluskan* (meratakan lekukan hasil sculpt, tanpa mengempiskan kartu rambut),
    *Kembungkan* (keluar searah permukaan; Shift = kempiskan).
  - *Simetri kiri-kanan*: titik pasangan di sisi lain kepala (dalam 6 mm dari bayangan cerminnya) ikut bergerak.
  - *Sasaran*: rambut, kumis & jenggot 3D, atau semua. Ctrl+Z di tampilan 3D = undo.
  - Cek tanpa layar `dev\sculpt_check.py <work> <id>`: grab, undo, simetri, inflate, smooth, Ctrl+Z.
- **Keandalan (Tahap 1 audit)**:
  - **Error di GUI tidak lagi hilang diam-diam**: setiap error tak tertangani dicatat di `work\gui_errors.log`,
    tampil di log bawah dan sebagai dialog, dan langkah yang sedang berjalan dihentikan (dulu generate bisa macet
    tanpa pesan, mis. saat nama `beard_box` bentrok).
  - **Pengaman tekstur**: hasil lukisan jenggot, preset jenggot dan pindah rambut dipakai hanya bila tidak mengubah
    bagian tekstur yang jauh lebih luas dari wajar (35% / 35% / 75%); bila ditolak, tahap sebelumnya dipakai dan log
    menulis `WARNING texture stage ...` (kasus wajah biru tidak bisa lagi merusak seluruh tekstur).
  - **Set uji & benchmark** (`dev\testset`, `dev\benchmark.py`): 16 foto dengan donor rambut yang dipilih manusia;
    skor ranking rambut (hit@1/@3/@10, MRR), bacaan jenggot per foto, dan `--render` untuk lembar kontak hasil
    generate semua foto + peringatan pengaman. Hasil per run disimpan di `dev\testset\hasil`.
  - **Smoke test GUI** (`dev\smoke_gui.py`): membuka semua tab, alat tekstur, panel sculpt, slider, terjemahan
    Inggris, hasil ranking → antrean generate, dan penangkap error, tanpa layar dan tanpa menjalankan pipeline.

- **Terima kasih kepada plople_** atas riset dan ekstensi komunitasnya (kategori donor rambut & jenggot, transfer
  tekstur jenggot dari base jenggot, backup ZIP saat pasang ke game, isi otomatis nama/ID pemain). Idenya menjadi
  bahan audit dan rencana perbaikan; dicantumkan juga di README rilis (bagian *Terima kasih*).

- **Sculpt rambut 3D (seperti Grab di Blender)** (tab 03 → Rambut → *Sculpt rambut 3D*): tombol *Mode sculpt*,
  *Ukuran kuas* (10–250 px) dan *Kekuatan*. Di 3D, klik kiri + seret menggeser titik rambut di dalam lingkaran kuas
  (paling kuat di tengah, memudar ke tepi; hanya lapisan terdepan, 3 cm dari yang terdekat), mis. melipat kepang
  yang terlalu panjang. Putar tampilan: Alt + seret / klik tengah; geser: klik kanan. *Undo sculpt* (30 langkah) dan
  *Reset sculpt*. Disimpan otomatis per ID (`work\sculpt_<id>.npz`) dan dimasukkan ke `hair_high.fmdl` saat
  TERAPKAN / EXPORT (`fit.sculpt_hair`, setelah slider rambut); rambut donor lain (jumlah titik beda) diabaikan.
  Yang sudah masuk build dicatat (`sculptbuilt_<id>.npz`), jadi 3D tidak menghitungnya dua kali.

- **Pemilihan rambut membedakan lurus vs keriting / kepang** (laporan: foto rambut lurus dapat rambut kepang):
  keselarasan arah helai diukur di foto dan di tekstur helai tiap donor (keriting / kepang / twist 0,33–0,41,
  lurus 0,69–0,94; disimpan di `library\hair_type.json`). Foto lurus → donor keriting / kepang turun peringkat, dan
  sebaliknya. Uji: foto pemain berambut panjang lurus & fotoku kini dapat rambut lurus (42402, 63677).
  Ambang untuk foto keriting masih tebakan (belum ada foto keriting untuk diuji).

- **Rambut panjang yang diikat / disisir ke belakang terbaca panjang** (laporan: foto rambut panjang ditarik ke
  belakang dapat rambut cepak): rambut yang menjuntai di samping leher / mengembang di dekat telinga (ikal, tipis)
  hanya diberi keyakinan rendah oleh segmentasi, sehingga terbuang dan zona samping dianggap "tidak ada rambut =
  cocok" - rambut cepak menang. Kini di bawah alis ambangnya lebih rendah, dan zona itu hanya dianggap cocok bila
  foto memang tanpa rambut di sana. Warna: rambut hitam & hitam yang terkena cahaya di foto dihitung satu warna
  (rambut lurus belah samping ditimpa lampu tidak lagi dihukum). Uji: foto rambut panjang diikat → rambut panjang
  terikat (39926); fotoku → rambut panjang (176045).

- **Jenggot kambing: tanpa garis kumis tipis di pipi** (laporan: garis dari sudut mulut turun ke rahang masih
  ada): lipatan pipi di foto terbaca sebagai helai tipis di bagian yang terlihat foto (batas dagu sebelumnya hanya
  untuk bagian yang tidak terlihat). Kini seluruh lukisan jenggot kambing dibatasi ke dagu di bawah bibir
  (selebar mulut, tepi lembut) dan area kumis.

- **Tepi rambut lukisan halus, tanpa gerigi & bintik terang** (laporan: rambut lukisan di pelipis bergerigi,
  tidak senatural jenggot): saat rambut donor dipindah, kulit donor disamakan ke warna kulit foto memakai alpha
  donor sebagai batas rambut. Alpha Konami hampir hitam-putih dan berlubang, sedangkan rambut lukisannya memudar
  halus; bagian tipis tanpa alpha ikut dicerahkan jadi warna kulit (tepi bergerigi, bintik terang di dalam
  rambut). Kini rambut juga dikenali dari gelapnya dibanding kulit donor, lubang alpha ditutup (lembut, bukan
  kotak), dan peralihan donor ↔ kulit foto dilebarkan. Diuji: fotoku (rambut 60893), 185200, CR.

- **Kumis + jenggot dagu tidak lagi jadi jenggot penuh** (laporan: foto hanya jenggot dagu & kumis, hasil jenggot
  sampai pipi & rahang): rahang yang dicukur tetap terbaca sedikit gelap (bayangan, tekstur kulit: ±0,27), jadi
  dulu dianggap berjenggot dan jenggot preset / library diteruskan ke seluruh rahang. Kini bila rahang < 0,3 dan
  jelas lebih tipis dari dagu, dibaca sebagai **jenggot kambing**: dagu (selebar mulut) + kumis saja, jambang dari
  rambut kepala, tidak dari jenggot. Kegelapan tipis (bayangan, bekas jerawat) tidak lagi dihitung jenggot.
  Jenggot penuh (185200) tidak berubah.
- **Slider baru *Pelipis maju & turun (tutup lukisan rambut)*** (tab 03 → Rambut, 0–25 mm; laporan: rambut lukisan
  di pelipis tidak bisa ditutup rambut 3D walau semua slider dicoba): rambut 3D di atas pelipis dibawa maju, turun
  dan merapat ke kepala, menutup tambalan rambut lukisan di sana (uji: rambut keriting 104052, 20 mm). Rambut
  lukisan tidak dihapus (percobaan menghapusnya membuat garis rambut dahi & pelipis jelek, dibatalkan).
- **Wajah / badan biru** (laporan: foto pemain berjenggot lebat jadi biru): beberapa titik wajah di jalur jambang
  jatuh di luar mesh base yang sempit (65240), nilainya NaN dan lewat blur menyebar ke seluruh tekstur. Titik itu
  kini diambil dari titik telinga, dan bila hasil lukisan jenggot tetap tidak valid, tekstur dibiarkan tanpa
  jenggot lukisan (tidak pernah tekstur rusak).
- Jenggot kambing: helai preset hanya di area yang dilukis dari foto (dagu & kumis), tidak di garis pipi / bekas
  jerawat yang sedikit gelap.
- **Pemilihan rambut lebih mementingkan bentuk daripada warna** (laporan: rambut kepang terpilih untuk rambut lurus
  belah samping): warna rambut kini berbobot separuh (warna bisa diubah lewat slider, bentuk tidak). Foto uji:
  kepang (siluet 0,42, warna sama persis) → rambut pendek (siluet 0,52).

- **Rambut lebih mengikuti foto** (laporan: tebal rambut & garis rambut dahi beda dari foto):
  - Pemilihan rambut kini juga menilai **dahi** (di antara mata, di atas alis: garis rambut / poni) sebagai zona
    tersendiri; sebelumnya kalah oleh area atas kepala yang luas, sehingga rambut cepak berdahi terbuka bisa menang
    atas foto berponi rendah (185200: dulu 116048, kini rambut yang turun ke dahi / lebat seperti foto).
  - Tinggi & volume rambut disesuaikan otomatis: rambut build dirender lewat kamera foto (kartu dengan alpha +
    rambut lukisan kulit kepala) dibandingkan dengan rambut hasil segmentasi foto, lalu slider *Jambul* dan
    *Volume* diatur (maks. +10 mm, diulang 3x; slider yang tidak berpengaruh, mis. samping yang hanya lukisan,
    dikembalikan ke 0). Masuk ke build, slider di tab 03 tetap 0 untuk penyesuaian manual. Log `hair fit n`.
  - Slider bentuk rambut kini juga menggerakkan kartu `fox_hair_transfer` (sebagian donor menggambar seluruh
    rambutnya dengan material itu; dulu slider poni / jambul / samping tidak berpengaruh pada rambut seperti itu).
- **Tanpa tambalan rambut base di pelipis** (laporan CR: tambalan rambut terang di samping mata): rambut / jambang
  yang dilukis di base di pelipis & jalur depan telinga tidak lagi tertinggal di bawah rambut donor (foto tanpa
  jenggot: sampai 3 cm di bawah mata; foto berjenggot: mulai 1,2 cm di atas mata, jambang tidak disentuh).

- **Tanpa sisa garis rambut base di dahi** (laporan: potongan lama dari base face di batas rambut dahi): saat
  rambut dipindah, kulit base yang tidak tertutup foto di area kepala (anak rambut tipis terang di garis rambut
  lama, kerutan dahi base; tidak terbaca sebagai rambut karena lebih terang dari kulit) kini diganti kulit donor
  rambut dengan warna kulit dahi **foto** (dulu kulit base / donor disamakan ke warna base). Dahi menyambung mulus
  sampai garis rambut baru. Uji: 185200 (poni menutup dahi), CR (dahi terbuka: sisa baji garis rambut lama hilang).

- **Jenggot otomatis dari preset library saat generate**: bila foto berjenggot / berkumis (base ber-UV template),
  jenggot tekstur Konami yang paling mirip dipilih dari preset tab 04 lalu dipasang menggantikan jenggot lukisan.
  Pencocokan: seberapa gelap tiap bagian area jenggot dibanding pipi (skala yang tidak jenuh, jadi stubble dan
  jenggot lebat beda), hanya di bagian yang terlihat foto; ketebalan diatur supaya segelap jenggot foto. Log:
  `beard preset 143.png from 47051 (difference 0.126, thickness 1.21)`; preset itu ditandai di grid tab 04 (bisa
  diganti). Centang *Jenggot foto diganti preset library yang paling mirip* (tab 03, bawaan aktif) untuk mematikan.
  - Penempelan preset kini juga memakai bagian jenggot donor yang tidak tertandai di alpha Konami (sering hanya
    garis rahang): yang jelas lebih gelap dari pipinya di area jenggot. Tepi pembersihan jenggot lama dihaluskan.
  - **Bentuk & gelap dari foto, helai dari preset** (laporan: jenggot kurang akurat dibanding foto, kumis tebal
    hilang, tepi jenggot bergerigi seperti sisir): di bagian yang terlihat foto, bentuk dan kegelapan jenggot
    diambil dari foto (juga bila naik lebih tinggi di pipi dari garis jenggot standar); helai dan warnanya dari
    preset, ditambah pola helai library di bagian yang presetnya kosong, makin tegas makin lebat jenggotnya.
    Bagian yang tidak terlihat (sisi, bawah dagu) memakai jenggot preset. Helai donor memudar di tepi area jenggot
    (tidak terpotong garis).
  - Tepi jenggot tidak bergerigi lagi & tanpa pita kulit terang di pipi (laporan: tepi bergerigi di pipi, dekat
    telinga, lubang terang di rahang): tutupan jenggot dari foto dihaluskan dengan gradasi landai (bukan ambang
    tajam), lubang kecil di dalam jenggot ditutup, dan di bagian yang terlihat foto kulit di sekitar jenggot adalah
    kulit foto itu sendiri (bukan kulit base, bukan jenggot lukisan yang memberi rumbai seperti sisir).
  - Lebih hitam & tebal seperti foto (laporan: jenggot foto hitam pekat di beberapa bagian, hasil lebih pudar):
    skala gelap dari foto tidak lagi berhenti di ±70%, jenggot lebat hampir hitam. Jambang: peralihan dari
    foto ke jenggot preset dan pudar helai di tepi area (depan telinga) dilebarkan, jadi tidak ada garis tegak.
  - Jambang dari foto tetap ada (laporan: foto rujukan berjambang, hasil tidak): di bagian yang tidak terlihat
    foto dipakai yang lebih gelap antara jenggot preset dan jenggot lukisan dari foto (jambang yang terbaca, sisi
    rahang), jadi preset stubble tidak menghapus jambang. Area lebar jenggot foto memudar sebelum tepi kotak kerja.
  - Tanpa garis datar di pelipis (laporan: garis datar di batas jenggot): area jenggot standar memotong ujung
    jambang lurus mendatar tepat di rambut pelipis, sehingga rambut di bawah garis itu ikut dibersihkan sebagai
    jenggot lama (warna & alpha). Ujung atas area kini memudar bertahap; berlaku juga untuk preset di tab 04.
- **Pencocokan presisi bentuk** (rujukan: PK "Pencocokan presisi"): setelah bentuk dicocokkan, kepala hasil dirender
  ulang, landmark-nya dicari lagi dan selisih dengan foto dikoreksi, diulang selama membaik (maks. 3 kali).
  Log `precision pass n: landmark gap x mm`; uji: 0,55 → 0,39 mm (185200), 0,60 → 0,43 mm; bila tidak membaik,
  hasil awal dipakai. Kontur wajah tetap dari foto ¾ / samping bila ada.
- **Hapus bayangan foto tidak lagi mencerahkan jenggot lebat & alis tebal**: gelap-terang besar kini dihitung
  dari kulit saja (bawaan 51% sejak perubahan sebelumnya ikut memudarkan jenggot foto).

- **Janggut (preset) di tab 04** (rujukan: tab Janggut PK Face Rebuilder): alat baru *Janggut (preset)* menampilkan
  grid jenggot dari tekstur library (jenggot lebat, tipis, kambing, kumis saja; 211 dari library pengembangan,
  duplikat tekstur Konami dibuang). Klik satu: jenggot wajah ini diganti, langsung tampil di 3D. Kulit di bawah
  jenggot lama memakai kulit base (berpori) dengan warna wajah ini, lalu helai jenggot donor ditempel sebagai
  gelap-terangnya terhadap kulit donor, jadi warnanya ikut kulit (dan slider *Warna kumis & jenggot*). *Ketebalan*
  0–150% diterapkan ulang langsung; *Tanpa jenggot (kulit bersih)*; Ctrl+Z membatalkan. Alpha wajah ikut diisi
  (shell kepala di game menggambar bulu jenggot dari situ). Disimpan di lapisan editan tab 04, jadi ikut
  SIMPAN EDITAN / TERAPKAN / EXPORT. Hanya untuk base ber-UV template (base ber-UV sendiri: grid nonaktif).
  - Preset dibuat sekali oleh pipeline (`beard.py presets <library>`, ±30 detik) ke `library\beard_presets\`.
  - Lapisan editan kini bisa membawa alpha; `push_pull` pindah ke `texedit.py` (GUI tidak memuat matplotlib).
  - `fitcache_<id>.npz` menyimpan `base_dir` (untuk cek UV template).

- **Tekstur one-click lebih bersih: warna besar dari base, detail dari foto** (rujukan: PK Face Rebuilder, yang
  memakai *Hapus bayangan foto* 0,51 dan *Kekuatan warna base* 0,70). Sebelumnya warna kulit foto hanya disamakan
  ke base secara rata-rata, jadi terang-gelap per bagian dari lampu foto ikut terbawa (hidung kemerahan, bercak pink
  di pipi, petak di sekitar mata). Slider baru *Kekuatan warna base* (tab 03 → Penempelan foto, bawaan 70%): warna &
  gradasi kulit skala besar diambil dari tekstur base, foto hanya menyumbang detail (pori, kerut, alis, kumis,
  jenggot; rata-rata dihitung dari kulit saja, jadi alis & jenggot tetap segelap foto). *Hapus bayangan foto* kini
  bawaan 51% (dulu 0). Diuji di 185200 (base 141708) dan foto CR (base 113528).

## 0.1.2-beta — 2026-11-16

Jenggot, kumis & alis dari foto, serta pilihan base kumis & jenggot 3D.

### Ringkasan untuk pengguna
- **Jenggot & kumis dari foto dibuat di tekstur wajah**: terdeteksi otomatis (gelap maupun terang), dilanjutkan ke
  rahang, bawah dagu dan jambang dengan helai seperti tekstur library; jambang hanya bila terbaca di foto, tidak
  sampai telinga. Slider *Jenggot foto sampai rahang & bawah dagu* dan centang *Paksa jenggot tekstur* (tab 03).
- **Alis, kumis & jenggot tidak lagi pudar jadi abu-abu**.
- **Pilihan base kumis & jenggot 3D** (tab 02): bawaan dari hair base, atau dari base lain; on/off dan warnanya tetap
  di tab 03 → Rambut.
- **Jenggot 3D yang diwarnai** kini tampil dengan warnanya di game (bukan warna kulit).
- **"no face found"** jarang terjadi lagi: wajah kecil di foto badan penuh kini ditemukan.

### Untuk pengguna versi sebelumnya
- Salin **`library\` dan `work\` saja** (bukan `gui_settings.json`); library 0.0.5–0.1.1 langsung bisa dipakai.
  Generate pertama membuat `library\beard_pattern.npz` sekali (beberapa detik).

### Detail

- **Bentuk jambang seperti tekstur Konami (segitiga siku)** (laporan: penempatan jambang kurang realistis): dari
  rata-rata alpha jenggot ±100 base berjenggot di library (disimpan di `library\beard_pattern.npz`, dibuat ulang
  otomatis), bentuk jenggot standar dipakai di bagian yang tidak terlihat foto: sisi tegak menempel di depan telinga
  naik menyambung ke rambut pelipis, sisi miring (garis pipi) turun ke sudut mulut; telinga sendiri kosong di peta
  itu. Bagian jambang di atas daun telinga hanya dipakai di sisi yang jambangnya terbaca di foto; selain itu
  potongan rendah seperti sebelumnya. Pita jambang buatan hanya untuk base bermesh khusus.

- **Jambang dari foto** (laporan: setelah perbaikan "melebar sampai telinga", jambang hilang padahal di foto ada):
  pita tepat di dalam tepi wajah di depan tiap telinga (tragus sampai daun telinga bawah) dinilai per sisi (gelap +
  butiran, seperti zona jenggot; jambang tipis pun terbaca: Rabiot 0,40 / 0,26, 185200 0,89 / 0,98). Bila ada
  (> 0,2) dan foto berjenggot, jambang dibuat sebagai pita sempit (±1,4 cm) di depan telinga, paling padat di dekat
  telinga dan menipis ke pipi & ke atas (sampai setengah jalan ke pelipis), hanya di permukaan depan telinga (tidak
  merembet ke telinga). Bila tidak terbaca, tidak dipaksakan.

- **Jenggot terang (coklat muda / kemerahan) terdeteksi & dibuat sampai sisi** (laporan: foto hanya menghadap depan,
  jenggot cuma di depan, area jambang kosong): jenggot terang di kulit terang hampir tidak lebih gelap dari pipi
  (0,15–0,20), jadi tidak terbaca dan hanya proyeksi foto yang tampil. Kini butiran helai ikut dihitung (jenggot
  terang 3,5–3,9× butiran pipi; stubble / klimis 0,8–1,8×). Helai jenggot terang dibuat lebih terang & berwarna
  (sebelumnya selalu helai gelap: abu-abu kecoklatan).

- **Pilihan base kumis & jenggot 3D** (tab 02, baris *Kumis & jenggot 3D*, dengan pratinjau): bawaan *Dari rambut
  (hair base)* seperti sebelumnya; bila dipilih base lain (manual, base ber-UV template), kartu kumis & jenggot 3D
  base itu dipindah ke kepala (seperti rambut) dan menggantikan kumis/jenggot 3D hair base. On/off kumis & jenggot
  3D dan *Warna kumis & jenggot* di tab 03 → Rambut berlaku untuk keduanya. Teksturnya ditulis sebagai `beard_*`
  (tidak bentrok dengan tekstur rambut, otomatis memakai warna kumis & jenggot). `fit.py --beard <folder face>`.
  - FMDL kini bisa ditulis ulang utuh: `fmdl.append_meshes` menambah mesh dari FMDL lain (vertex, wajah + LOD,
    format vertex, material + tekstur + parameter, grup tulang; tulang dipetakan per nama), diuji: tulis ulang tanpa
    perubahan identik, mesh tambahan sama persis dengan sumbernya.
  - Kartu kumis/jenggot ber-material *transfer* (warna dari kulit di game) yang diberi warna kini selalu dapat
    material helai biasa: bila tidak ada yang bisa dipinjam, dibuat (`fmdl.plain_hair_material`).

- **Jenggot tekstur bertekstur helai seperti library & tidak lagi melebar sampai telinga**:
  - Donor pola dipilih dari jenggot library yang helainya paling terlihat (keriting, helai berkilau, tepi alami;
    bukan sekadar yang terluas). Detail helainya (terang relatif terhadap sekitarnya) dipakai di seluruh jenggot:
    di posisi aslinya di mana donor berjenggot (arah tumbuh benar), dan sebagai tumpukan potongan jenggot padat
    donor di tempat lain. Cache lama `library\beard_pattern.npz` dibuat ulang otomatis.
  - Batas sisi: di bagian yang tidak terlihat foto, jenggot memudar sampai titik kontur wajah di depan telinga
    dan batas atasnya di sisi lebih rendah (laporan: jenggot menutup sampai depan telinga).

- **Jenggot tekstur lebih alami & deteksi lebih teliti**:
  - Deteksi: hanya yang jelas lebih gelap dari pipi **dan** berbutir seperti rambut (bayangan di bawah bibir, bayangan
    dagu dan garis tepi wajah di foto tidak lagi terbaca jenggot); bagian yang jauh lebih gelap tetap terbaca walau
    halus (inti jenggot lebat). Tepi oval wajah tidak dihitung, masker bibir diperlebar.
  - Dipelajari dari tekstur berjenggot di library: jenggot Konami padat di dalam, tepinya menipis berserabut, dan
    **alpha** wajah menandai jenggot (shell kepala menggambar "bulu"-nya dari situ). Kini jenggot tekstur: bentuk dari
    foto (dihaluskan, padat di dalam), helai menipis di tepi, variasi bagian dalam dari jenggot terlengkap di library
    (dicari sekali, disimpan `library\beard_pattern.npz`; hanya untuk base ber-UV template), alpha ikut diisi.
  - Helai selalu gelap; jenggot yang di foto tampak terang berarti helai lebih jarang (stubble = bayangan gelap
    berbutir halus, bukan noda terang). Gelapnya dihitung dari kulit di sekitar jenggot (pita terang di batas foto
    hilang).
  - *Paksa jenggot tekstur* memakai bentuk jenggot library (bukan seluruh zona sampai hidung).

- **Alis, kumis & jenggot dari foto tidak lagi pudar jadi abu-abu** (laporan 185200: alis tebal hitam di foto jadi
  abu-abu di tekstur). Penyamaan warna kulit foto ke base (*Warna kulit ikut base*) memakai rata-rata & sebaran seluruh
  area foto; base yang jenggotnya sudah dihapus mulus, foto penuh alis/kumis/jenggot gelap, jadi kontras foto
  dipadatkan. Kini statistiknya hanya dari kulit, dan bagian yang jauh lebih gelap dari kulit tetap sedalam di foto
  (alis 185200: 0,74 → 0,40 × terang kulit; foto 0,24, sisanya karena resolusi foto).
- **Jenggot & kumis foto dibuat di tekstur wajah** (tab 03 → Penempelan foto): foto dibaca per zona (kumis, dagu,
  rahang: seberapa gelap dibanding pipi; berjenggot 0,30–0,44, klimis/stubble tipis 0,03–0,17). Bila berjenggot,
  pola jenggot foto dipetakan ke tekstur dan dilanjutkan ke sisi rahang, cambang dan bawah dagu (yang tidak terlihat
  dari depan) sebagai helai pendek dengan warna & kegelapan jenggot foto, berhenti di garis leher; juga sebagai
  tekstur halus di peta normal. Hanya kumis / hanya jenggot ikut terbaca. Slider *Jenggot foto sampai rahang & bawah
  dagu* (0–150%, 0 = mati) dan centang *Paksa jenggot tekstur*; *Hapus kumis & jenggot foto* tetap mematikannya.
  Slider *Warna kumis & jenggot* ikut mewarnai jenggot tekstur ini.

- **Jenggot 3D yang diwarnai tampil warna kulit di game** (laporan 185200): kartu jenggot donor memakai material
  `fox_hair_transfer_mat`, yang di game mewarnai kartu dari tekstur wajah di akarnya (`Base_Tex_2` = face_bsm_alp,
  UV kedua); atlasnya sudah hitam tapi jenggot tetap sewarna kulit dagu, sedangkan preview memakai warna atlas.
  Kini kartu yang seluruhnya kumis/jenggot (dipertahankan dan diberi warna *Warna kumis & jenggot*) memakai material
  helai biasa dari atlas yang sama, jadi warnanya ikut slider. Tanpa warna jenggot, materialnya tetap bawaan donor.
- Judul grup berisi "&" (mis. *Warna kumis & jenggot*, *Rahang & dagu*) tampil "_" di Qt; kini tampil benar.

- **"no face found" saat memilih base & rambut**: detektor MediaPipe hanya menemukan wajah yang cukup besar di foto
  (gagal untuk foto badan penuh / foto besar dengan wajah kecil, ±5–15% lebar foto). Kini bila tidak ketemu, foto diberi
  bingkai (wajah terpotong di tepi) lalu dicari per jendela (60 / 40 / 25% ukuran foto) dan titik wajah dihitung ulang
  di sekitar wajahnya (selisih rata-rata 0,7 px dari foto asli; foto tanpa wajah ditolak dalam ±0,2 s). Bila memang
  tidak ada wajah, GUI menjelaskan foto seperti apa yang dipakai (bukan hanya "lihat log").

## 0.1.1-beta — 2026-11-15

Patch perbaikan untuk 0.1.0-beta.

### Ringkasan untuk pengguna
- **Model kaki tidak lagi mirror** setelah *Ambil model lengan & paha* dari folder Data (mis. FL 2027): model diambil
  dari patch yang dipasang lewat Sider (yang digambar game), dan aplikasi menyebut sumbernya.
- **Tab 07** lebih jelas: boleh isi folder game atau folder Data-nya; tombol tampil "Ambil model lengan & paha".

### Untuk pengguna versi sebelumnya
- Salin **`library\` dan `work\` saja** (bukan `gui_settings.json`); library 0.0.5–0.1.0 langsung bisa dipakai.
- Dari 0.1.0-beta: bila kaki di tab 04 berlabel *Both legs (mirrored)*, klik sekali **Ambil model lengan & paha** di
  tab 07 (folder yang sama boleh).
- Tato kaki (`thigh_bsm`) hanya tampil di game bila patch-nya memuat tekstur paha per pemain (FL 2027: ya; di
  Garuda PES 2026 belum terlihat tampil).

### Detail
- **Model kaki kembali mirror setelah "ambil model" dari folder Data** (mis. FL 2027): yang dibaca adalah model
  bawaan di CPK Data (kaus kaki pendek/panjang: kedua kaki di setengah kiri, mirror), padahal game menggambar model
  dari livecpk sider (`New Model_Global`: tiap kaki di setengah teksturnya sendiri, sama di FL dan Garuda). Kini
  `cpk.root` di `sider.ini` (folder game / SiderAddons di atas folder Data) dibaca dulu, sesuai prioritas sider.
  Setelah mengambil model, aplikasi menyebut sumbernya (patch Sider, atau peringatan bila hanya CPK Data bawaan).
  Tab 07: label kini "Folder game atau Data-nya"; tombol tampil "Ambil model lengan & paha" (dulu "&" jadi garis
  bawah: "Fetch arm _thigh models").
  **Untuk pengguna:** bila kaki di tab 04 berlabel *Both legs (mirrored)* padahal patch-nya memakai
  `New Model_Global`, klik sekali lagi *Ambil model lengan & paha* di tab 07 (folder yang sama boleh).

## 0.1.0-beta — 2026-11-15

### Ringkasan untuk pengguna
- **Tato**: alat *Tempel gambar* di tab 04 untuk wajah/leher, lengan dan kaki. Tempel dengan klik di tekstur **atau
  langsung di model 3D** (bayangan tato tampil saat kursor diam di model), tato membungkus mengikuti lengan / leher /
  kaki dan bisa melingkar penuh (*Ulang di belakang*). Lebar & tinggi terpisah dengan kunci proporsi, latar gambar
  dibuang otomatis. Tato leher juga bisa diambil dari foto (*Leher dari foto*).
- **Lengan & kaki**: tekstur `arm_bsm` (lengan, terbaca game) dan `thigh_bsm` (kaki) per pemain, dengan kulit bersih
  sewarna wajah; model 3D lengan/kaki asli diambil dari game atau patch (tab 07), label kaki/lengan KANAN-KIRI pemain,
  pilihan varian kaus kaki. Tab 05 menampilkan tangan & kaki. Tato lengan base tidak lagi ikut terbawa.
- **Tampilan**: tab 04 ringkas (pengaturan mengikuti alat, nilai slider tampil, panel bisa diperlebar), kanvas & 3D
  ikut membesar saat jendela di-maximize, kontrol mouse 3D (kiri putar, tengah bebas, kanan geser), panduan posisi
  di semua tekstur; tab 02 menampilkan pratinjau base & rambut terpilih.
- **Tempel tato lebih cepat** (laporan: lag saat menempel / bayangan di 3D): titik-titik model disimpan sekali per tekstur
  dengan grid ruang 2 cm, dan perhitungan hanya untuk titik di sekitar kursor (bukan 4 juta texel); bayangan hover hanya
  menyusun area tato di atas tekstur yang disimpan. Hasil identik; tempel 2–4× lebih cepat (lengan ±0,09 s, kaki
  ±0,14 s untuk ukuran tato biasa).
- **Tato kaki tidak tampil di game** (laporan 60447, padahal tato kaki pack Enzo 128281 tampil): `thigh_bsm.ftex`
  ditulis dengan header template library (1 mip, v2.03, byte 0x14 = 0). Kini paha memakai header yang terbukti tampil
  (v2.04, rantai mip penuh 12, byte 0x14 = 1, identik dengan file Enzo). Lengan tidak diubah (sudah tampil).
  Perlu simpan ulang tab 04 + install ulang, lalu game dibuka ulang.
- **Tato nyasar ke sisi dalam paha**: tebakan awal jari-jari silinder (dari perubahan normal) di resolusi penuh bisa
  0,14 m, sehingga lingkaran penampang mencakup kedua kaki dan berpusat di antaranya; tato ikut tergambar di sisi
  dalam paha. Tebakan awal kini dibatasi 4–8 cm (ukuran lengan/kaki/leher), lalu disesuaikan ke penampang asli.
- **Bayangan tato di 3D mengikuti kursor**: dihitung di setengah resolusi (seperempat kerja, lalu diperbesar; tempel
  tetap resolusi penuh) dan diperbarui tiap ±40 ms selama mouse bergerak (dulu baru muncul setelah kursor diam 120 ms,
  lalu 0,2–0,4 s). Kaki: ±80 ms per update.
- **Perbaikan "Building face failed ... 'None\#Win\face.fpk'" (base None)**: pilihan otomatis hanya mengambil base
  bertanda UV template; di library tanpa tanda itu (langkah *Menandai base template UV* belum selesai / library lama /
  isinya base bermesh khusus saja) daftar base kosong dan GUI mengirim `None` sebagai folder base. Kini kalau tidak ada
  base template, semua base dinilai (rambut bawaan base dipakai); kalau library benar-benar kosong, muncul pesan untuk
  membangun ulang library di tab 07.
- **Base bermesh kepala khusus** (±23% library): tab 02 kini menjelaskan bahwa rambut donor tidak bisa dipindahkan ke
  base itu (dulu pilihan rambut diam-diam diabaikan).

### Untuk pengguna versi sebelumnya
- Seperti biasa: salin **`library\` dan `work\` saja**, bukan `gui_settings.json`. Library 0.0.5–0.0.7 langsung bisa
  dipakai; build pertama memindai library sekali (±1,5 menit) untuk kulit lengan/kaki.
- Untuk preview & tato lengan/kaki yang tepat: tab 07 → *Folder Data game* (atau folder livecpk patch yang berisi
  `common_package.fpk`) → **Ambil model lengan & paha**.
- Tato kaki per pemain tampil di game bila patch mendukung `thigh_bsm` per pemain (mis. Garuda; dicek dengan face
  Enzo Fernández 128281).

### Rilis & pengemasan
- Versi melompat ke 0.1.0 (banyak fitur baru). README publik diperbarui (tato, lengan & kaki, tab 07 model).

### Base dengan mesh kepala khusus: pilihan rambut dikunci & dijelaskan — 2026-11-15
- Laporan pengguna: dengan base 100159 rambut apa pun yang dipilih, hasilnya tetap rambut bawaan base. Penyebab: 100159
  memakai mesh kepala sendiri (2374 verteks, UV bukan template Konami); pemindahan rambut butuh UV yang sama (kulit
  kepala & cat rambut donor disalin per UV), jadi build melewatinya dan hanya menulis satu baris di log.
- Tab 02 kini memeriksa base terpilih (`uv_template.json` dari library, atau langsung `hairmatch.is_template` untuk
  folder manual): bila bukan template, pilihan rambut & *Pilih manual…* rambut dinonaktifkan, muncul penjelasan kuning,
  dan pratinjau rambut menampilkan rambut base. Diuji: 100159 → terkunci + pesan; 91143 → normal.

### Model kaki dari patch sendiri (common_package.fpk) — 2026-11-15
- Dibedah face 128281 (Enzo Fernández, punya tato kaki): tidak ada trik khusus — hanya `thigh_bsm.ftex` DXT5 2048²,
  alpha penuh, tata letak sama; tatonya di separuh **kanan** tekstur. Model paha per pemain di patch (mis.
  `face/real/<id>/#Win/thigh_*.fmdl` dari addon "Extra Curved Legs") juga tidak merujuk `thigh_bsm`: teksturnya
  diberikan game per pemain, sama seperti lengan.
- Model paha patch Garuda (`New Model_Global/common_package.fpk`) memakai separuh kiri untuk satu kaki dan separuh
  kanan untuk kaki lain di **semua** varian; model Football Life mencerminkan kedua kaki pada kaus kaki pendek &
  panjang. Label tetap "kedua kaki = separuh kiri" salah untuk patch seperti ini.
- `body.fetch_models` kini memakai lebih dulu `common_package.fpk` dari folder yang diisi (folder livecpk patch),
  baru CPK game untuk sisanya; label kaki dihitung dari model (`body.legs_share_half`); material yang dinamai ulang
  patch (`thigh_mat.001`/`.002`) dikenali. Diuji: model Garuda terbaca (6 model), ketiga varian = kaki terpisah.
- Face 60447 pengguna: `thigh_bsm` yang terpasang di livecpk masih versi lama (belum di-export/install ulang).

### Bayangan tato di 3D, kontrol mouse 3D, panel bisa diperlebar, tangan & kaki di tab 05 — 2026-11-15
- **Bayangan tato saat hover**: dengan alat *Tempel gambar*, kursor yang diam sebentar (120 ms) di model 3D
  menampilkan tato di titik itu (salinan layer, `Viewport.hovered` → `_hover_3d`), jadi bentuk bungkusnya terlihat
  sebelum klik; keluar dari model / bagian lain → tekstur asli kembali. Bayangan ini juga jadi "garis bantu" bungkus.
- **Kontrol mouse 3D**: klik kiri + seret = putar (orbit), klik tengah (scroll) + seret = putar bebas (roll &
  tanpa batas kemiringan), klik kanan + seret = geser X/Y; roda = zoom; klik ganda = reset. Hanya klik kiri tanpa
  seret yang menempel tato.
- **Panel kiri tab 04 bisa diperlebar**: panel, kanvas dan 3D kini satu splitter, semua batas bisa diseret (tombol
  tidak terpotong lagi).
- **Tab 05 menampilkan tangan & kaki** di bawah preview kepala: tiap lengan (tegak, depan) dan kaki depan & belakang,
  dengan tekstur lengan/paha build + tatonya (perlu model lengan/paha dari tab 07). Diuji: tato lengan tampil, ±1 s.
- Diuji dengan event mouse sungguhan di jendela GL: hover → bayangan tampil, layer asli tetap kosong; keluar → hilang;
  klik → tertempel; seret kanan → geser; seret tengah → roll 20°.

### Bungkus tato mengikuti sumbu anggota tubuh — 2026-11-15
- Dulu sumbu silinder = arah "bawah" tekstur di titik klik dan jari-jari dari lengkung setempat: di siku / lekukan
  arah itu miring, jadi pusat bungkus terasa di lipatan siku dan tato harus diulang-ulang. Kini (`texedit.decal`)
  lingkaran dicocokkan ke penampang model di titik klik dan 2,5 cm di kedua sisinya; sumbu = garis melalui pusat-pusat
  penampang (diulang 3×, satu sisi saja di pergelangan / dagu), jari-jari & pusat dari penampang di titik klik, untuk
  semua tempel 3D (bukan hanya lingkar penuh). Diuji: tiga tato di lengan atas, dekat siku & lengan bawah sejajar
  arah lengan; gelang lingkar penuh mengikuti kemiringan lengan bawah; paha tegak; leher lingkar penuh rapi.

### Tempel tato dengan klik di preview 3D; varian kaki = panjang kaus kaki — 2026-11-15
- **Klik di model 3D (tanpa menyeret) menempel tato di titik itu** (alat *Tempel gambar*): wajah/leher di view wajah,
  lengan & kaki di view tubuh. `viewport.pick` mencari segitiga terdepan di bawah kursor (pakai posisi verteks
  seperti yang digambar, termasuk slider bentuk) → UV → texel, lalu `TexCanvas.place_tattoo` (decal 3D yang sama
  dengan klik di kanvas 2D). Menyeret tetap memutar model. Diuji: UV hasil pick = UV verteks yang diklik (lengan &
  wajah), tato tertempel.
  Perbaikan: klik di 3D tidak menempel apa pun karena `QObject.receivers` dipanggil dengan sinyal (PySide6 hanya
  menerima string) dan error di setiap lepas klik; pemeriksaan itu dibuang. Diuji dengan klik mouse sungguhan
  (QTest) di jendela GL: tato tertempel.
- Uji di game pengguna: tato lengan terbaca; **tato kaki tidak** — model paha game hanya merujuk tekstur umum
  `character/common` (patch memakai `thigh_1..4_bsm` per warna kulit); `thigh_bsm` per pemain perlu Thighmod. Label
  target kini "perlu Thighmod di game".
- Varian kaki ternyata mengikuti **Panjang Kaus Kaki** di game (screenshot pengguna), bukan celana: pilihan kini
  *Kaus kaki standar / pendek / panjang*.

### Tampilan tab 02 & 04 dirapikan — 2026-11-15
- **Tab 04 lebih ringkas**: grup *Tekstur* (pilihan + varian kaus kaki + panduan; catatan rambut hanya untuk tekstur
  rambut), *Alat* jadi grid 2 kolom, lalu pengaturan **mengikuti alat**: *Kuas* (ukuran, kekerasan, opacity, warna)
  atau *Tato* (muat, lebar, tinggi, putar, rantai, opacity, lingkar penuh) saat *Tempel gambar* aktif. Undo/Redo/Hapus/
  Lihat seluruh tekstur dalam grid 2×2; bantuan dilipat di *Tips dan pintasan*.
- **Semua slider tab 04 menampilkan nilainya** (px, %, °).
- **Responsif saat di-maximize**: kanvas & 3D dalam splitter yang bisa digeser dan ikut membesar; kanvas menyesuaikan
  ukuran sendiri sampai pengguna zoom/geser; jarak kamera preview lengan/kaki mengikuti rasio view (lengan tidak
  terpotong di view sempit); log di bawah lebih pendek dan tidak ikut membesar.
- **Tab 02: pratinjau base & rambut terpilih berdampingan** (render depan dari cache thumbnail picker; dibuat di
  latar belakang bila belum ada; "Bawaan base" menampilkan rambut base).

### Tato: leher dari foto, alat tempel tato, lengan & paha — 2026-11-15
- **Leher dari foto (tato leher)**: slider baru *Leher dari foto, mis. tato leher (%)* (tab 03 → Tekstur, Penempelan
  foto; bawaan 0). Foto utama kini juga boleh mengisi leher (kulit badan dari segmentasi, baju tidak), makin ke bawah
  makin tinggi nilainya (100% ≈ sampai kerah). Diuji foto dengan tato sayap di leher: bagian yang terlihat ikut.
- **Alat "Tempel gambar (tato)"** di tab 04: muat gambar (PNG transparan, atau gambar hitam di latar putih: putih jadi
  transparan, `texedit.tattoo_image`), atur ukuran & putaran (pratinjau mengikuti kursor), klik untuk menempel; tinta
  dikalikan dengan kulit di bawahnya (pori tetap terlihat), Opacity kuas berlaku (`texedit.stamp`). Bisa di wajah/leher,
  tekstur rambut, lengan dan paha.
- **Lengan & paha** (`body.py`): game membaca `arm_bsm.ftex` (±820 face di library membawanya: paket tato lengan) dan
  `thigh_bsm.ftex` (perlu Thighmod) dari folder face. Keduanya kulit penuh, jadi tab 04 menyediakan kulit lengan/paha
  bersih dari library yang warnanya paling dekat dengan kulit wajah lalu disamakan (`armraw/thighraw_<id>.png`;
  daftar sekali dibuat di `library/body_skin.json`, ±1,5 menit pada build pertama). Ditulis ke folder face hanya bila
  dicat (TERAPKAN / SIMPAN EDITAN: `texedit.py bakebody`); dikosongkan → dihapus lagi.
- **Perbaikan**: `arm_bsm`/`arm`/`thigh_bsm` milik base tidak lagi ikut tersalin ke hasil (dulu tato lengan pemain
  base ikut terpasang).
- **Lengan & paha hanya dicat di area yang dipakai model, plus preview 3D perkiraan**: model lengan/paha asli ada di
  data game yang terenkripsi (CPK game dan patch), jadi area pakai dicari dari teksturnya: semua tekstur lengan
  (paha) satu ukuran berbagi tata letak UV (panel kulit di atas latar polos), rata-rata "bukan latar" dari hingga 60
  tekstur library per ukuran = mask tata letak (`library/body_masks/<part>_<w>x<h>.png`, dibuat bersama
  `body_skin.json` v2). Kuas & tato dipotong ke mask (`clip`), latar di kanvas digelapkan. Panel 3D tab 04 berganti
  ke preview tabung (`body.preview_mesh`: tiap panel dibungkus jadi tabung selebar panel di tiap ketinggian),
  langsung ikut tiap sapuan. Diuji: tato di tepi panel terpotong; preview lengan & paha tampil.
- **Model lengan & paha asli dari data game** (bila arsipnya terbaca): tab 07 punya *Folder Data game* + tombol
  *Ambil model lengan & paha*. `cpk.py` (hanya baca: daftar isi CPK + isi satu file, tabel CRI standar; arsip
  terenkripsi ditolak) mengambil `arm.fmdl`, `hand_l/r.fmdl`, `thigh_short/middle/long.fmdl` dari
  `model/character/common` ke `library/body_models` (`body.fetch_models`). Tab 04 lalu memakai model itu untuk
  preview 3D dan memotong cat/tato tepat ke UV-nya (`body.uv_mask`, gabungan ketiga varian paha karena yang tampil
  tergantung celana); tanpa model tetap preview tabung + mask dari tekstur. Model tidak ikut rilis aplikasi, dibaca
  dari game milik pengguna. Diuji: data SP Football Life 2027 terbaca (6 model, UV cocok dengan `arm_bsm`/
  `thigh_bsm`), data Garuda PES 2026 terenkripsi → pesan jelas, preview perkiraan tetap.
- **Tato di lengan & paha menempel di permukaan 3D dan berlanjut melewati sambungan panel**: tiap texel dipetakan ke
  titik dan normal model (`body.texel_map`; untuk paha satu varian dengan cakupan UV terluas, `body.surface`), lalu
  `texedit.decal` memproyeksikan gambar ke bidang singgung di titik yang diklik (tegak mengikuti arah atas tekstur,
  ukuran dalam texel di titik itu) dan mengisi semua texel yang titiknya kena, juga yang di seberang sambungan UV;
  sisi yang membelakangi (sisi lain lengan) tidak. Tanpa model asli dipakai mesh tabung. Wajah & rambut tetap tempel
  2D. Diuji: tato di tepi panel lengan muncul juga di tepi seberangnya dan menyambung di 3D; sama di paha.
- Ujung tato lebar (mis. tribal) terputus: proyeksi bidang membuang bagian yang melingkar ke samping. Kini tato
  **dibungkus silinder**: sumbu searah "bawah" tekstur, jari-jari dari laju belok normal ke samping di titik klik;
  posisi tato = (panjang busur mengelilingi sumbu, jarak sepanjang sumbu). Diuji gambar tribal pengguna di lengan &
  paha: utuh dari empat sisi.
- **Lebar & tinggi tato terpisah** (slider *Lebar tato* / *Tinggi tato*, menggantikan *Ukuran tato*; saat gambar dimuat
  diisi sesuai rasio aslinya), di tempel 2D, decal 3D dan pratinjau kursor. Tombol rantai **🔗 Lebar & tinggi
  terkunci** (bawaan): menggeser satu slider ikut mengubah yang lain (proporsi saat dikunci / proporsi gambar baru);
  dilepas (⛓ bebas) = ukuran bebas.
- **Latar gambar tato dibuang otomatis untuk warna apa pun**: dulu hanya putih (tinta = gelapnya). Kini warna latar
  diambil dari tepi gambar dan tinta = beda warnanya dari latar (Lab), jadi latar abu-abu/krem/berwarna hilang dan
  tinta berwarna tetap (`texedit.tattoo_image`). Diuji gambar sleeve pengguna (latar 247) dan versi berlatar krem:
  latar alpha 0, sleeve melilit lengan penuh.
- **Tato di tekstur wajah juga dibungkus 3D (leher)**: peta texel → titik dari kulit build itu sendiri (`face_high` +
  kulit kepala yang memakai `face_bsm_alp`, tanpa head shell; `body.skin_surface`), jadi tato di leher melingkar ke
  samping & belakang seperti di lengan. Peta dibuat ulang bila face.fpk berubah (TERAPKAN). Tekstur rambut tetap 2D.
  Diuji: tato tribal di leher depan tampil menyambung dari depan, samping dan belakang.
- **Opsi "Ulang di belakang (lingkar penuh)"**: desain yang hanya bagian depan ditempel di depan dan diulang di sisi
  seberang (diputar 180° mengelilingi sumbu), masing-masing tepat setengah keliling, jadi bertemu di samping
  (`texedit.decal(back=True)`). Lebar otomatis = setengah keliling di titik klik, tinggi mengikuti rasio slider.
  Keliling diukur dari penampang di titik klik: sumbu = sumbu dunia terdekat dengan arah bawah tekstur (model game
  berpose tetap: leher & paha tegak, lengan ke samping), lingkaran dicocokkan ke titik setinggi klik dengan jangkauan
  yang makin ketat (paha sebelah tidak ikut). Lengkung lokal saja salah (tenggorokan lebih tajam dari leher: 2 vs
  4,9 cm). Diuji desain leher pengguna: depan, samping & belakang menyambung; juga gelang di lengan & paha.
- **Pilihan varian celana untuk paha** di tab 04 (muncul saat mengedit Paha): sedang / pendek / panjang. Tekstur paha
  satu file, tapi `thigh_middle` memakai separuh kiri untuk satu kaki dan separuh kanan untuk kaki lain, sedangkan
  `thigh_short` dan `thigh_long` memakai separuh kiri untuk kedua kaki (dicerminkan). Pilihan menentukan model preview
  dan permukaan tempel tato (`body.model_parts(only=...)`); area pakai tetap gabungan semua varian. Diuji: tato di
  separuh kiri → satu kaki (sedang), kedua kaki (pendek, panjang); editan tetap saat berganti varian.
- **Label sisi di kanvas lengan & paha**: separuh kiri tekstur = sisi **KANAN** pemain, separuh kanan = **KIRI** (tata
  letak seperti pemain dilihat dari depan: `hand_l` di +x memakai separuh kanan); celana pendek/panjang: "Kedua kaki
  (dicerminkan)" / "Tidak dipakai celana ini".
- **Panduan posisi di semua tekstur tab 04**, dengan centang *Tampilkan panduan posisi* (on/off): wajah = Wajah
  (depan), Telinga KANAN/KIRI pemain, Leher depan & belakang, Kulit kepala — dihitung dari model 3D build itu sendiri
  (`body.face_guides`: titik terdepan = hidung; leher 12–16 cm di bawah hidung, belakangnya di garis tengah = tepi
  tekstur); rambut = Helai rambut (+ Salinan kumis & jenggot bila atlas dibagi); lengan = + Tangan KANAN/KIRI pemain.
  Label berlatar gelap, tetap di dalam area tekstur.
- Diuji: base 100112 (punya lengan bertato) → hasil tanpa `arm_bsm`; tempel tato di lengan (diputar 20°) dan leher →
  `arm_bsm.ftex` dan `face_bsm_alp.ftex` berisi tato; layer dikosongkan → `arm_bsm` terhapus. Belum dicek di game.

## 0.0.7-beta — 2026-11-15

### Ringkasan untuk pengguna
- **Foto tersenyum / mulut terbuka**: mulut ditutup dan senyum dinetralkan otomatis (sudut bibir turun, mulut tidak
  melebar, gigi hilang, lipatan senyum dihaluskan), jadi wajah di game berdiri dengan mulut tertutup. Bisa dimatikan
  di tab 03 → Tekstur → *Tutup mulut terbuka & netralkan senyum di foto*.
- **Warna mata / iris**: pilih warna iris (atau preset coklat / hazel / hijau / biru / abu-abu / hitam), kekuatan
  dan kecerahan, dengan pratinjau tekstur mata (tab 03 → Tekstur).
- **Kumis & jenggot 3D punya salinan atlas sendiri**: edit tekstur rambut dan warna rambut 3D tidak lagi mengenai
  cambang/jenggot; slider *Warna kumis & jenggot* kini juga mewarnai kumis/jenggot 3D.
- **Cat di tekstur rambut tetap warnanya**: yang dicat di tab 04 tampil persis seperti dicat, walau warna rambut 3D
  digeser.

### Untuk pengguna versi sebelumnya
- Seperti biasa: salin **`library\` dan `work\` saja**, bukan `gui_settings.json`. Library 0.0.5/0.0.6 langsung bisa
  dipakai.
- Face di `work\` perlu di-**Generate / TERAPKAN** ulang agar fitur baru terpakai. Editan tekstur rambut lama pada
  donor berkumis/berjenggot 3D tidak terbawa (atlasnya kini dibagi dua).
- Belum dicek di game: atlas rambut yang lebih lebar (mis. 4096×512) dan apakah game mencampur warna mata dari data
  pemain. Mohon laporkan hasilnya.

### Rilis & pengemasan
- README publik diperbarui untuk 0.0.7 (mulut & senyum, warna mata, atlas kumis/jenggot).

### Senyum di foto dinetralkan — 2026-11-14
- Setelah mulut ditutup, senyum masih terbawa (sudut bibir naik, mulut lebar). `mouth.close` kini juga melemaskan
  senyum dalam warp yang sama: sudut bibir turun ke garis bibir, mulut menyempit setengah jalan menuju lebar istirahat
  (0,62 jarak mata); bibir ikut sesuai jaraknya dari tengah, kulit dekat sudut setengahnya. Bayangan gelap sudut senyum
  yang ikut terseret (piksel jauh lebih gelap dari bibir di dekat sudut) ditambal dari sekitarnya.
- Senyum dikenali bila sudut bibir > 0,03 jarak mata di atas garis bibir (`mouth.smile`; foto netral −0,01, senyum
  lebar 0,10). Foto contoh: sudut 0,104 → −0,009, lebar 0,89 → 0,64; foto netral tidak berubah. Opsi diganti nama
  **Tutup mulut terbuka & netralkan senyum di foto** (bawaan aktif).
- Lipatan senyum (nasolabial) dihaluskan (`mouth.soften_folds`): pita sepanjang landmark 129→203→206→216→212 (dan
  sisi kanan 358→…→432), di dalamnya kecerahan skala lipatan diganti versi yang jauh lebih halus (hanya mengangkat yang
  gelap); pori/bulu halus dan warna tetap. Hanya saat tersenyum.
- Batasan: pipi yang terangkat dan sisa lipatan tipis tetap; kerut mata (crow's feet) tidak disentuh.

### Cat di tekstur rambut tetap warnanya (tidak ikut warna rambut 3D) — 2026-11-14
- Laporan: headband dicat pink di tab 04, di 3D tampil biru. Editan ditempel sebelum slider warna rambut 3D, sehingga
  ikut digeser hue-nya. Kini warna rambut diterapkan dulu ke atlas, editan di atasnya (`texedit.final_hair`; build,
  `bakehair`). Kanvas tab 04 menampilkan atlas yang sudah diwarnai (cat mendarat di warna yang terlihat) dan mengikuti
  slider warna (tertunda 250 ms); preview 3D menerima tekstur akhir tanpa diwarnai ulang shader (`set_texture(final=True)`).
- Diuji: cat pink + hue 150 → bagian dicat tetap (255, 20, 148), sisanya ikut hue; di GUI hue 150 → −60 cat tetap.

### Mulut terbuka di foto ditutup (senyum bergigi) — 2026-11-14
- Foto dengan mulut terbuka (senyum memperlihatkan gigi) membuat mesh ikut terbuka (bolong) dan gigi tertempel di
  bibir. Kini, sebelum fitting, foto ditutup mulutnya (`mouth.py`): warp thin-plate spline 2D yang membawa tepi dalam
  bibir bawah ke bibir atas, lalu bibir bawah, dagu dan rahang bawah naik setinggi celahnya (memudar ke sudut rahang);
  bagian di atas mulut tetap. Sisa gigi ditambal dari warna bibir (inpaint pada area mulut terbuka yang ikut di-warp)
  dan diberi garis pertemuan bibir yang tipis. Landmark lalu dideteksi pada foto yang sudah tertutup, sehingga bentuk
  dan tekstur sepakat.
- Hanya bila celah bibir dalam > 0,04 jarak mata (foto biasa ±0,001; senyum bergigi contoh 0,10). Berlaku untuk foto
  utama dan foto tambahan. Opsi **Tutup mulut yang terbuka di foto** di tab 03 → Tekstur, grup Penempelan foto
  (bawaan aktif). Senyum tipis (sudut bibir, pipi) tetap.
- Diuji foto senyum bergigi dengan base 127703: dulu mulut mesh bolong, kini tertutup tanpa gigi.

### Warna mata / iris — 2026-11-14
- Bola mata digambar game dari `eye_sclera_bsm.ftex` di folder face (tidak dirujuk `face_high`; ±25% base membawanya
  dan 233 dari 380 berbeda-beda, jadi pembuat patch memang mewarnai mata lewat file ini). Iris bawaannya abu-abu,
  sehingga geser hue tidak berguna: warna diberikan sebagai **tint** yang mempertahankan detail terang-gelap iris.
- Tab 03 → Tekstur, grup **Warna mata / iris** (diterapkan saat TERAPKAN): tombol warna iris + preset (coklat tua,
  coklat, hazel, hijau, biru, abu-abu, hitam), kekuatan warna (%), kecerahan iris (%), dan pratinjau tekstur mata
  (bola mata tidak tampil di 3D).
- `texproj.iris_mask`: iris dideteksi dari profil kecerahan melingkar (pupil = tengah gelap, tepi iris = setengah jalan
  ke putih mata), karena ukuran iris/pupil berbeda antar file; pupil dan putih mata tidak diwarnai.
  `texproj.recolor_eye`, `fit.eye_color` (tekstur sebelum diwarnai disimpan sebagai `eyeraw_<id>.png`).
- Base tanpa tekstur mata memakai yang pertama dari library, hanya bila warna mata diatur.
- Diuji 8 tekstur mata berbeda (mask pas), base 91143 (punya sendiri) dan 130404 (dari library), pratinjau GUI.
  Belum dicek di game; game mungkin juga mencampur warna mata dari data pemain.

### Kumis & jenggot 3D punya salinan atlas sendiri (cambang tidak ikut warna/edit rambut) — 2026-11-14
- Masalah (0.0.6): jenggot 3D donor memakai atlas helai yang sama dengan rambut (donor 111079: 24% atlas, seperempatnya
  juga dipakai helai rambut), sehingga edit tekstur rambut dan warna rambut 3D ikut mengenai cambang/jenggot.
- `fit.split_atlas`: bila kumis/jenggot 3D dipakai dan berbagi atlas dengan rambut, semua tekstur ber-UV material itu
  (atlas, normal, srm, trm) ditulis dua kali lebih lebar (kedua separuh = aslinya); UV0 helai rambut dipadatkan ke
  separuh kiri, kartu kumis/jenggot ke separuh kanan. Hanya nilai UV0 yang berubah (`Fmdl.set_uvs`, di tempat); cube
  map dan `Base_Tex_2` (face_bsm di kartu transfer, UV1) tidak disentuh; dibatalkan bila tekstur dipakai `face_high`
  atau UV di luar 0..1. `ftex.write_like(size=...)` menulis ukuran baru (lebar/tinggi di header 10/12, mip penuh).
- Separuh kanan diwarnai dengan set **Kumis & jenggot** (build, `bakehair`, preview 3D lewat `splitTex`); daftar
  atlas terbelah disimpan di fitcache (`beard_split`). Di tab 04 separuh kanan atlas = salinan khusus kumis & jenggot.
- Diuji: 111079 dan 130404 terbelah (atlas 2048×512 → 4096×512, pendamping 1024×256 → 2048×256), 104697 (tanpa
  jenggot) tidak berubah; seluruh separuh kiri dicat kuning → rambut kuning, kumis/jenggot/cambang tetap. Perlu dicek
  di game (tekstur lebih lebar).

## 0.0.6-beta — 2026-11-14

### Ringkasan untuk pengguna
- **Edit tekstur rambut di tab 04**: pilih "Rambut: …" di *Tekstur yang diedit* lalu cat / stamp / haluskan atlas
  helai rambut (berlaku untuk semua helai yang memakai pola itu, mis. warnai ujung = ujung semua rambut). Kanvas edit
  kini tanpa lag.
- **Warna terpisah**: rambut 3D, rambut cat di kulit kepala, alis, serta kumis & jenggot punya slider warna sendiri.
  Warna rambut tidak lagi mengenai mata.
- **Kumis 3D & jenggot 3D**: centang terpisah untuk memakai kumis / jenggot 3D dari donor, plus slider bentuknya
  (tebal, panjang, maju/mundur). Slider rambut tidak lagi menggeser kumis/jenggot.
- **Slider leher** "Besar / kecil leher": sisi kiri-kanan dan belakang leher ikut, sambungan ke badan tetap.
- **Rambut pirang platina / abu-abu** di base dikenali sebagai rambut (tidak lagi berubah warna kulit).

### Untuk pengguna versi sebelumnya
- Seperti biasa: salin **`library\` dan `work\` saja**, bukan `gui_settings.json`. Library 0.0.5 langsung bisa
  dipakai (tidak perlu dibangun ulang).
- Face di `work\` perlu di-**Generate / TERAPKAN** ulang sekali agar mask mata/alis/kumis, slider leher dan slider
  kumis & jenggot berfungsi.
- Slider warna rambut lama kini hanya untuk helai 3D; rambut cat di kulit kepala diatur di grupnya sendiri.

### Rilis & pengemasan
- README publik diperbarui untuk 0.0.6 (edit tekstur rambut, warna terpisah, kumis & jenggot 3D, leher).

### Slider kumis & jenggot 3D, perbaikan simpan & lag edit tekstur rambut — 2026-11-14
- **Error saat SIMPAN EDITAN tekstur rambut** (`FileNotFoundError ... hair2_parts_bsm_alp.ftex`): `work` menyimpan
  `hairraw_<id>_*.png` sisa donor sebelumnya, dan editor ikut menampilkannya. Kini editor hanya menampilkan tekstur
  yang ada di build, dan TERAPKAN menghapus `hairraw` sisa donor lama.
- **Kanvas edit lambat saat mewarnai**: tiap sapuan menyusun ulang dan menyalin seluruh gambar (atlas + kotak-kotak).
  Kini hanya kotak di bawah kuas yang diperbarui dan gambar layar memakai memori yang sama
  (`TexCanvas._refresh`): 35 ms → 0,1 ms per sapuan pada atlas 1024².
- **Slider bentuk kumis & jenggot 3D** (tab 03 → Rambut, grup "Bentuk kumis & jenggot 3D"): kumis tebal, kumis
  panjang (turun), jenggot tebal, jenggot panjang (turun), kumis & jenggot maju/mundur; langsung di 3D. Slider rambut
  tidak lagi menggeser kumis/jenggot (menempel di wajah). Saat build `post_hair` menandai verteks kumis/jenggot
  (`hair.beard_faces`) beserta arah keluar dari kulit (`hairshape.beard_data`), disimpan di fitcache
  (`beard_kind/out/w/off`) agar preview 3D memakai data yang sama; `portrait.load_scene` kini mencatat file & indeks
  mesh tiap bagian. Butuh Generate/TERAPKAN ulang. Diuji donor 111079: jenggot +20 mm, kumis +5 mm, rambut +30 tanpa
  menggeser jenggot.

### Edit tekstur rambut di tab 04 — 2026-11-14
- Tab 04 punya pilihan **Tekstur yang diedit**: Wajah (`face_bsm_alp`) atau tiap tekstur helai rambut dari build ini
  (`Rambut: hair_parts_bsm_alp`, …). Alat sama dengan wajah (stamp, haluskan, kuas warna + pipet, kembalikan,
  undo/redo); bagian transparan atlas tampil di atas kotak-kotak. Cat hanya mengubah warna, bentuk/alpha helai tetap.
  Hasil langsung tampil di 3D (`Viewport.set_texture`) dan tetap ikut slider warna rambut 3D.
- Batasan: per titik atlas dipakai rata-rata 16–164 kartu rambut (diukur di 5 donor), jadi cat berlaku untuk semua
  helai yang memakai pola itu, bukan satu helai di kepala.
- Layer per tekstur `texedit_<id>_<nama>.npz` di samping `hairraw_<id>_<nama>.png`, berisi sidik jari tekstur asli
  (`texedit.fingerprint`): setelah donor rambut diganti, editan lama diabaikan, tidak ditempel ke atlas lain.
  Dipakai saat TERAPKAN (`fit.post_hair`) dan SIMPAN EDITAN / EXPORT (`texedit.py bakehair`). Generate otomatis
  menghapusnya seperti editan wajah.
- Layer editor kini mendukung tekstur tidak persegi (atlas rambut 2048×512).
- Diuji: atlas 104697 sepertiga kiri dicat merah → helai yang memakainya merah di render; `bakehair` + hue 120 →
  hijau; build ulang dengan donor 130404 di folder sama → editan diabaikan; alur GUI (pilih tekstur, cat, pindah,
  simpan) headless.

### Warna rambut / alis / kumis-jenggot terpisah, kumis 3D & jenggot 3D terpisah, leher sisi ikut — 2026-11-14
Masukan pengguna setelah tes di game (rambut magenta: alis ikut berwarna, rambut cat di kulit kepala jadi aneh):
- **Empat set warna** (masing-masing kecerahan, saturasi, hue, kontras, uban) di tab 03 → Rambut:
  **Rambut 3D (helai)** (`hair_*`), **Rambut cat di kulit kepala** (`scalp_*`), **Alis** (`brow_*`),
  **Kumis & jenggot** (`beard_*`). Dulu satu set mewarnai helai, rambut cat dan alis sekaligus.
  - Area di tekstur: alis dari landmark alis (`texproj.brow_mask`), kumis-jenggot dari zona jenggot (`beard.zone`),
    sisanya rambut cat; disimpan di fitcache (`brows`, `beardzone`) bersama `eyes` (`texproj.load_masks`).
  - Alpha base tidak menandai kumis/jenggot (rata-rata 0 di zona itu) dan alis foto bisa di luar alpha base, jadi di
    kedua mask itu bobot dari uji warna saja (`texproj.region_weights`).
  - Jenggot 3D yang punya tekstur sendiri (nama mengandung beard/barba/…) memakai set kumis & jenggot; yang berbagi
    tekstur dengan rambut ikut warna rambut 3D.
  - Preview 3D: tekstur bobot kini per bagian (r rambut cat, g alis, b kumis-jenggot), shader memakai 4 set warna.
  - Opsi lama `hair_*` kini hanya untuk helai; rambut cat tidak lagi ikut otomatis.
- **Kumis 3D dan jenggot 3D jadi dua centang** ("Pakai kumis 3D…", "Pakai jenggot 3D…"). Kumis sering satu kartu
  dengan janggut dagu, jadi dipisah per segitiga: di atas garis bibir dan selebar mulut + 1 cm = kumis. Diuji donor
  111079: 231 segitiga kumis + 937 jenggot; keempat kombinasi tampil benar.
- **Slider leher kini mengenai sisi kiri-kanan dan belakang leher**: dulu batas atasnya tinggi dagu, sehingga sisi
  leher (yang naik sampai sudut rahang) tidak ikut dan hanya tenggorokan yang bergerak. Kini batas atas mengikuti garis
  rahang (`shape.JAW_LINE`), telinga dan bahu dikecualikan (di luar tragus setinggi sudut rahang ke atas), kerah tetap
  0 mm.

### Warna rambut tidak lagi mengenai mata, opsi jenggot 3D, slider leher — 2026-11-14
- **Mata ikut berubah warna saat slider warna rambut digeser** (laporan pengguna, preview 3D): iris di
  `face_bsm_alp` gelap dan berada di dalam mask alpha, sehingga terhitung "rambut". Saat Generate kini dibuat mask
  bukaan mata di UV (`texproj.eye_mask`: landmark kelopak → UV verteks terdekat, disimpan di fitcache sebagai `eyes`),
  dan pewarnaan rambut memakai `hair_weight_for` (tanpa mata) di build, preview 3D dan simpan editan tekstur.
  Diuji rambut +67: area mata praktis tidak berubah (selisih 3,6 vs 31,8 di rambut). Di game bola mata adalah model
  terpisah di depan tekstur ini, jadi efeknya di game kemungkinan kecil, tapi kini tidak terjadi sama sekali.
  Face lama perlu di-Generate ulang (fitcache lama tidak punya mask mata).
- **Opsi "Pakai jenggot 3D dari donor rambut / base"** di tab 03 → Rambut (bawaan: tidak, jenggot 3D dibuang;
  diterapkan saat TERAPKAN). Opsi tekstur `donor_beard`. Diuji donor 130404: jenggot tetap dan ikut warna rambut.
- **Slider leher "Besar / kecil leher"** (±20 mm diameter) di tab 03 → Bentuk, grup Leher, langsung terlihat di 3D.
  Field langsung (`shape.head_field`): leher bergeser radial dari porosnya. Tepi bawah leher (kerah, tersambung ke
  badan di game) miring: rendah di depan, ±14 cm lebih tinggi di belakang, jadi efek dipudarkan menurut jarak ke tepi
  itu (0 dalam 1,5 cm, penuh dari 5 cm) dan memudar di bawah dagu. Diuji ±20: kerah bergeser 0 mm, leher tengah
  10 mm. Butuh Generate ulang (fitcache baru menyimpan `neck_axis` / `neck_ring`).

### Rambut terang (pirang platina / abu-abu) dikenali di tekstur wajah — 2026-11-14
- `texproj.hair_weight` hanya mengenali rambut yang lebih gelap atau lebih abu dari kulit. Rambut terang di base
  (±1% dari 1.328 base beralpha mask: 144434, 116113, 126415, 36945, 140200, …) dianggap kulit, sehingga
  `lift_around` / `seam_correct` menyamakannya dengan warna kulit foto (platina jadi kekuningan/oranye), koreksi warna
  kulit ikut mengenainya, dan slider warna rambut tidak mengubahnya.
- Bila alpha base adalah mask rambut asli (`texproj.real_alpha`), texel yang lebih terang dari kulit di dalam mask itu
  kini dihitung rambut (bibir di dalam mask lebih gelap & merah, jadi tidak ikut). `seam_correct` kini juga melihat
  mask alpha base. Base tanpa mask (alpha putih) tidak berubah: di sana sorotan terang akan ikut terhitung.
- Base berambut gelap (91143, 130404) menghasilkan bobot yang sama persis seperti sebelumnya.
- Diuji base 116113 (platina, tanpa donor): rambut cat tetap platina; sebelumnya kekuningan.

## 0.0.5-beta — 2026-11-14

### Ringkasan untuk pengguna
- **Perbaikan "Building face failed" (`PermissionError` pada `face.fpk`)**: face base yang bertanda read-only (dari
  sebagian patch) tidak lagi membuat Generate atau instal ke game gagal.
- **Jenggot 3D donor tidak ikut terpasang**: rambut dari donor berjenggot kini hanya membawa rambut kepalanya;
  rambut panjang / gimbal tetap utuh.
- **Opsi baru "Hapus kumis & jenggot foto (%)"** di tab 03 → Tekstur (bawaan 0 = tetap).
- **Kulit bekas jenggot base tidak lagi licin seperti plastik**: diberi pori sesuai pipi.
- **Pemilihan rambut otomatis lebih tepat**: bentuk atas kepala dan samping dinilai terpisah; rambut berbahan kulit
  ikut dikenali.
- **Donor dengan tekstur ber-alpha putih** (mis. rambut hitam di kulit gelap) tidak lagi meninggalkan bercak kulit
  di fade.

### Untuk pengguna versi sebelumnya
- Seperti biasa: salin **`library\` dan `work\` saja**, bukan `gui_settings.json`.
- Klik **Bangun / perbarui library** sekali: indeks rambut dibangun ulang (versi 3). Bisa dihentikan dan
  dilanjutkan.
- Error `template is FTEX format 9` sudah diperbaiki sejak 0.0.4-beta; pengguna 0.0.3 cukup update.

### Rilis & pengemasan
- README publik diperbarui untuk 0.0.5 (opsi hapus kumis, cara update).

### Gagal generate karena file read-only / base BC7 — 2026-11-14
Laporan dari 3 pengguna (face 105243 dan 35113 dibedah):
- **`PermissionError` pada `work\<id>\#Win\face.fpk`** (base 153694): file base dari sebagian patch bertanda
  read-only, dan `shutil.copytree` (copy2) ikut menyalin tanda itu ke folder kerja, sehingga `face.fpk` hasil tidak
  bisa ditulis. Sekarang folder base disalin isinya saja (`make_test.copytree`, tanpa atribut), dan penghapusan folder
  lama (`make_test.rmtree`) juga menghapus file read-only, termasuk sisa build versi lama. Instal ke livecpk
  (`export.py`) memakai keduanya, jadi face lama read-only di livecpk juga bisa diganti/dikembalikan.
  Direproduksi dengan base 35113 yang di-set read-only → error yang sama; setelah perbaikan build, export, instal di
  atas face read-only dan restore lolos.
- **`ValueError: template is FTEX format 9; pass convert=True`** (base 142435 dan 35113): base bertekstur BC7. Ini
  sudah diperbaiki di 0.0.4-beta (tekstur base BC7/BC5/DXT1 ditulis ulang sebagai DXT5); log pengguna berasal dari
  0.0.3 (`fit.py` baris 354). Diuji ulang base 35113 + rambut 46732 → face jadi normal.

### Jenggot 3D donor / base tidak lagi terpasang — 2026-11-14
- Banyak base menyimpan jenggot sebagai kartu 3D di `hair_high` (biasanya `fox_hair_transfer_mat`, kadang menyatu
  di mesh `fox_hair_mat` bersama rambut kepala; survei 600 donor: ±150 mesh). Saat rambut dipindah, jenggot itu ikut
  ke wajah hasil.
- `post_hair` kini membuang kartu jenggot (`hair.beard_faces`). Segitiga dianggap jenggot bila titik tengahnya di
  bawah tinggi tragus, tidak lebih dari 3 cm di belakang telinga, dan ≤2 cm dari kulit wajah/leher. Keputusan diambil
  **per kartu** (potongan mesh yang tersambung; jenggot dan rambut kepala selalu kartu terpisah) dengan suara
  terbanyak: kartu jenggot yang melewati batas ikut terbuang utuh, rambut panjang yang ujungnya menyentuh rahang tetap.
  Segitiga dijadikan degenerate di index buffer (`Fmdl.set_faces`), ukuran buffer tetap. Berlaku untuk rambut donor
  maupun rambut base sendiri. Uji sintetis: `dev/beard_cards_check.py`.
- Indeks pemilihan rambut tidak diubah (jenggot masih ikut siluet zona bawah), supaya pengguna tidak perlu
  mengindeks ulang seluruh library.
- Diuji (render, base 91143): donor berjenggot 130404, 111079, 156803, 120309 → jenggot 3D hilang, rambut kepala utuh;
  rambut panjang/gimbal 134425, 118178, 171618 tetap utuh (118178 kehilangan kartu janggut tipisnya saja).
  Batas awal (di bawah hidung, per segitiga) masih menyisakan potongan cambang di 111079.

### Base beralpha putih — 2026-11-14
- Survei: ±2,3% base ber-UV template (42 dari 1.803 sampel) punya alpha `face_bsm_alp` yang bukan mask rambut
  (35 hampir putih semua). Untuk mereka mask rambut dihitung dari warna (`texproj.hair_weight`).
- Masalah nyata: rambut hitam di kulit gelap (mis. donor 130404) hanya terdeteksi setengah per texel, sehingga
  saat jadi donor, fade di kulit kepala penuh bercak warna kulit (`hair.match_skin` menggeser texel yang dianggap
  kulit). `texproj.hair_mask` kini mengisi area yang rata-ratanya jelas rambut (blur w/128, smoothstep 0,25–0,45)
  untuk mask berbasis warna. Base dengan alpha yang benar tidak berubah.
- Diuji: base 128990 (jenggot tebal), 143128, 139886 terdeteksi baik; donor 130404 sebelum/sesudah → fade rapi.
- Ditemukan: donor yang punya jenggot 3D di `hair_high` (mis. 130404) ikut memasang jenggotnya ke wajah hasil
  (diperbaiki, lihat di atas).

### Opsi hapus kumis & jenggot dari foto — 2026-11-14
- Slider baru **Hapus kumis & jenggot foto (%)** di tab 03 → Tekstur, grup "Penempelan foto" (bawaan 0 = kumis &
  jenggot foto tetap; diterapkan saat TERAPKAN). Memakai penghapus berewok yang sama dengan base (`beard.remove`, zona
  kumis–jenggot–dagu, bibir aman) pada hasil tekstur, dengan warna acuan pipi foto dan pori pipi base.
- Diuji foto pengguna (kumis + jenggot dagu tipis): 50% memudarkan, 100% klimis; jerawat di pipi tetap.
  Garis tegak di tengah dagu pada render preview sudah ada juga di 0% (dari renderer preview, bukan tekstur).

### Kulit bekas jenggot base tidak lagi seperti plastik — 2026-11-14
- Area jenggot base yang dihapus diisi warna halus (`push_pull`) + 25% detail aslinya (helai jenggot), sehingga rahang,
  dagu dan bawah dagu rata tanpa pori. Normal map-nya juga diratakan (licin di game).
- Sekarang diberi pori: noise berpita sempit (ukuran pori), kekuatannya disamakan dengan kekasaran pipi tengah
  base yang paling bersih (`beard.cheek_roughness`, landmark 50 / 280). Normal map mendapat tonjolan dari gradien noise
  yang sama. Noise ber-seed tetap, jadi hasil pipeline dan GUI sama.
- Percobaan pertama (potongan pipi asli disusun berulang dengan pantulan) menampakkan pola wajik; diganti noise.
- Diuji base 91143 (pipi berpori → rahang ikut berpori) dan 170167 (pipi halus → tetap halus).

### Pemilihan rambut otomatis lebih tepat — 2026-11-14
- **Skor siluet per zona**: dulu satu IoU untuk seluruh bingkai, sehingga area atas kepala yang besar menentukan
  segalanya. Untuk foto pengguna (rambut sedang, turun di samping) yang terpilih buzz cut 60893; rambut samping
  di foto hampir tidak berpengaruh. Sekarang skornya rata-rata IoU di atas alis dan IoU di samping/bawah alis
  (`hairmatch.BROW_Y`); zona yang sama-sama tanpa rambut dihitung cocok. Pilihan teratas untuk foto itu jadi
  rambut sedang dengan samping turun (63677, 123499).
- **Rambut berbahan kulit**: ±7% face patch menggambar rambutnya dengan material kulit (`fox_skin_mat`,
  `fox_skin_mat.002`) bertekstur rambut (mis. poni tebal 152089). Dulu rambut itu tidak terhitung di indeks rambut,
  tidak ikut slider rambut, tidak ikut pewarnaan rambut, dan ikut mengacaukan ukuran kepala untuk slider.
  `hairshape.skin_hair` mengenalinya (tekstur selain `face_bsm_alp`, `dummy`, jenggot); dipakai di indeks,
  slider (pipeline & viewport), dan pewarnaan.
- Indeks rambut versi 3: dibangun ulang sekali lewat "Bangun / perbarui library" (11.835 face: 6 menit 42 detik,
  tanpa gagal).
- Diuji: foto pengguna → rambut otomatis 63677 (rambut sedang disisir ke belakang, samping turun) menggantikan
  buzz cut 60893; Ronaldo depan → potongan pendek berjambul. Donor 152089 (rambut berbahan kulit): slider panjang
  & poni kini menggerakkan rambutnya, pewarnaan ikut (L 24,6 → 33,8).
- `dev/hair_eval.py`: lembar perbandingan mask rambut foto vs donor teratas + thumbnail.

## 0.0.4-beta — 2026-11-14

### Ringkasan untuk pengguna
- **Face BC7 kini bisa jadi base** (±1.400 face tambahan, sering face patch terbaik); tekstur wajahnya ditulis
  sebagai DXT5 berheader Konami. Sudah dicek terbaca baik di game.
- **Pemilihan rambut lebih pintar**: rambut yang dicat di kulit kepala (pendek / fade) ikut dinilai, bukan hanya
  mesh helai rambut.
- **Tidak ada lagi garis pemisah rambut–wajah**: kulit kepala kini memakai cat donor rambut sepenuhnya, dahi dari
  foto tetap utuh sampai garis rambut.
- **Cambang & jenggot donor tidak ikut terbawa** ke sisi wajah dan rahang.
- **Kulit tidak belang** di dahi atas, rahang, bawah dagu dan leher: kulit di sekitar wajah disamakan dengan warna
  kulit foto.
- **Slider baru**: Seluruh dagu maju/mundur & naik/turun (slider dagu lama tetap untuk dagu belah); rambut
  Geser kiri/kanan, naik/turun, maju/mundur dan Samping maju/mundur.

### Untuk pengguna versi sebelumnya
- Seperti biasa: salin **`library\` dan `work\` saja**, bukan `gui_settings.json`.
- Klik **Bangun / perbarui library** sekali: face BC7 diperiksa ulang sebagai base dan indeks rambut dibangun ulang
  (versi 2). Bisa dihentikan dan dilanjutkan. Face lama di `work\` perlu di-Generate ulang agar perbaikan
  tekstur terpakai.

### Rilis & pengemasan
- README publik diperbarui untuk 0.0.4 (base BC7, slider baru, cara update).

### Belang kulit di dahi atas dan leher — 2026-11-14
Hasil uji pengguna dengan dua base berbeda (91143, 170167) masih belang.
- **Pita terang di dahi atas**: zona rambut mulai 2 cm di atas alis, dan di situ dahi dari foto ditimpa kulit donor
  yang hanya digeser rata-rata warnanya. Sekarang di mesh wajah kulit foto/base tetap dipakai; donor hanya diambil
  bila donor punya rambut di situ atau base punya rambut yang tidak dimiliki donor. Kulit kepala (di luar mesh wajah)
  tetap seluruhnya dari donor. Normal map ikut aturan yang sama; mask rambut (alpha) tetap dari donor.
- **Penyamaan kulit donor jadi lokal**: kulit donor yang masih dipakai mengambil warna dasar kulit target di sekitarnya
  (diisi ke kulit kepala dengan `push_pull`), sementara detail halusnya tetap milik donor.
- **Mask rambut**: `texproj.hair_mask` memakai alpha bila alpha memang mask rambut (gelap di pipi), selain itu deteksi
  warna. Deteksi warna saja gagal untuk rambut hitam di donor berkulit gelap, sehingga rambut cat jadi
  belang-belang terang. `hairmatch` sekarang memakai fungsi yang sama.
- **Garis di leher**: penyamaan warna kulit base di sekitar wajah kini dua arah (bagian yang lebih terang juga
  diturunkan) dan memudar sepanjang 1/3 tekstur. Dengan 1/8 tekstur, ujung pudarnya meninggalkan garis diagonal dari
  telinga ke tenggorokan.

### Kulit belang di rahang/leher, slider seluruh dagu & rambut samping — 2026-11-14
- **Kulit penutup lebih gelap dari kulit foto**: rahang dan bawah dagu base yang jenggotnya dihapus (L≈110) jauh lebih
  gelap daripada wajah di foto (L≈135), jadi ada pita gelap mengelilingi rahang. `texproj.lift_around` sekarang
  menaikkan warna dasar kulit base di luar tepi luar foto ke tone kulit foto. Acuannya warna khas pita tepi foto,
  bukan per titik, karena tepi foto membawa bayangan rahangnya sendiri. Hanya bagian yang lebih gelap yang
  dinaikkan, dan efeknya memudar ±1/8 tekstur dari wajah. Detail base tetap; lubang di dalam wajah (bibir, mata) dan
  rambut cat tidak disentuh. Mengikuti pengaturan "Sambungan halus otomatis".
- **Slider Seluruh dagu maju/mundur dan naik/turun**: slider "Dagu maju/mundur" lama hanya menggeser titik tengah
  dagu (cocok untuk dagu belah), sehingga sisi dagu tetap menonjol. Slider baru menggeser semua landmark di bawah
  bibir bawah, penuh dalam 2,5 cm dari ujung dagu dan memudar sampai 5,5 cm ke arah sudut rahang.
- **Slider rambut Samping maju/mundur** (±20 mm): rambut samping kini bisa digeser maju/mundur, bukan cuma
  dipanjangkan/dipendekkan.

### Garis rambut–wajah, sisa berewok, slider geser rambut — 2026-11-14
Dari uji di game (face 60447): ada garis pemisah antara rambut/kulit kepala dan wajah, sisa berewok di sisi
rahang/leher, dan belum ada slider untuk menggeser rambut.
- **Garis pemisah di garis rambut**: `hair.hair_zone` hanya menghitung texel milik mesh wajah (face_high). Kulit kepala
  ada di mesh kulit `hair_high` (milik donor setelah transplantasi), jadi cat kulit kepala donor tidak pernah tersalin:
  kulit kepala tetap memakai cat base (misalnya afro), dan di tepi atas dahi muncul busur gelap dari cat donor yang
  terpotong. Sekarang texel di luar mesh wajah selalu memakai cat donor, sehingga garis rambut menyambung.
- **Sisa berewok di rahang/leher**: zona belakang kepala dulu mulai 0,5 cm di belakang titik tragus, jadi cambang dan
  jenggot donor di depan telinga sampai rahang ikut tersalin (pita gelap bergerigi). Sekarang mulai 2 cm di belakang
  tragus (di balik telinga). Kumis dan jenggot dagu dari foto tetap (wajah orangnya sendiri).
- **Slider geser rambut X/Y/Z** (kiri-kanan, naik-turun, maju-mundur, ±15 mm): menggeser seluruh rambut (kartu,
  shell, transfer) supaya pas dengan garis rambut. Kulit kepala tidak ikut bergeser. Terjemahan EN ditambahkan.

### Face BC7 jadi base — 2026-11-14
- Pengguna mengonfirmasi tekstur BC7 terbaca baik di game → face BC7/BC5/DXT1 (±1.430, sering face patch terbaik)
  kini boleh jadi **base**, bukan cuma donor rambut. Base: 10.391 → **11.812**.
- Tekstur wajah base (`face_bsm_alp`, `face_nrm`) ditulis ulang sebagai DXT5 (`ftex.write_like(..., convert=True)`).
  Dicek: normal map BC7/BC5/DXT1 terbaca dengan susunan kanal yang sama dengan DXT5 Konami (X di R, Y di G, B 0, A 255),
  jadi tidak perlu tukar kanal. Tekstur lain (srm, trm, rambut) disalin apa adanya (BC7).
- **Header DXT5 hasil konversi disamakan dengan tekstur DXT5 Konami**: selain format, file BC7/BC5 membawa flag 0x0111
  dan tipe tekstur 0x01000003 / 9; dulu hanya field format yang diganti (juga dipakai pewarnaan ulang rambut BC7).
  Sekarang flag 0x0011 dan tipe 3, sama byte-per-byte dengan header face Konami.
- Library: tidak lagi menolak format tekstur (file yang hilang tetap ditolak); rekaman "khusus donor rambut" dari
  0.0.3 diperiksa ulang otomatis lewat "Bangun / perbarui library"; satu folder yang diindeks ulang memakai rekaman
  terakhirnya.
- **Sumber base yang foldernya sudah tidak ada diabaikan** (ditemukan: folder SP Football Life 2027 sudah dihapus tapi
  masih tercatat → base dari sana bisa terpilih lalu generate gagal).
- **Pilihan base otomatis hanya dari base ber-UV template Konami** (`library.rank(..., template_only=True)`, bila
  rambut dipindah): uji pertama memilih base BC7 131949 bermesh custom → rambut donor tak bisa dipasang, base memakai
  rambutnya sendiri (terang, jabrik, jauh dari foto). ±separuh face BC7 bermesh custom; mereka tetap bisa dipilih
  manual (rambut bawaan base).
- Diuji: Ronaldo 6 foto dengan base 4522 (BC7) → face_bsm_alp & face_nrm DXT5 berheader Konami, hasil render rapi;
  alur otomatis foto 302214028 & lembar Ronaldo berjalan (rambut donor terpasang). **Belum dicek di game.**

### Rambut yang dicat di kulit kepala ikut dinilai — 2026-11-14
- Siluet rambut base dulu hanya dari mesh helai; banyak face membuat rambut pendek/fade dengan **cat di tekstur**
  (kulit kepala & head shell) → dinilai seolah botak di sisi. Sekarang cat rambut ikut dihitung: dari masker alpha
  bila alpha bisa dipercaya (gelap di pipi), selain itu dari warna (`texproj.hair_weight`); hanya di luar "wajah dalam"
  (hull alis, mata, hidung, mulut) dan di atas hidung, supaya alis dan jenggot tidak terhitung.
- Indeks rambut versi 2 (`hairmatch.INDEX_VERSION`): dibangun ulang sekali lewat "Bangun / perbarui library".
- Analisis: rambut Ronaldo asli di PES (4522) tetap kalah skor untuk foto lembar Ronaldo — bentuk rambut 4522
  (buzz cut terang) memang berbeda dari rambut di foto itu (atas gelap bervolume); pilihan otomatisnya wajar.
  Kesan mirip pada 4522 datang dari gaya fade/teksturnya, bukan siluetnya.

## 0.0.3-beta — 2026-11-14 (public beta pertama)

### Ringkasan untuk pengguna
- **Nama baru: Okarin Face Generator** (sebelumnya "Face Builder"); exe `OkarinFaceGenerator.exe`.
- **Banyak foto & lembar foto**: foto depan, ¾ kiri/kanan, samping 90° (boleh satu gambar lembar berisi beberapa
  sudut — dipotong otomatis). Foto paling lurus otomatis jadi foto utama; tiap foto diberi label jenisnya.
- **Bentuk dari garis luar wajah** di foto ¾ dan samping (pipi, rahang, profil jidat–dagu, garis bawah rahang).
- **Tekstur lebih rapi**: area foto mengikuti kulit wajah asli (pipi sampai telinga, dahi sampai garis rambut),
  foto samping ikut mengisi tekstur, alis tidak ganda, warna antar foto disamakan, penghapus berewok base baru
  (batas foto–base tidak lagi kelihatan).
- **56 slider bentuk wajah** (20 baru, mis. bibir atas/bawah terpisah, kelopak, alis dalam, cekungan pipi),
  rentang per slider.
- **±1.900 face BC7 bisa jadi donor rambut** (sebelumnya terbuang dari library).
- Library: pilihan base sama dengan 0.0.1 lagi (perbaikan dari 0.0.2), indeks ±1,4× lebih cepat dari 0.0.1.
- Pemberitahuan lisensi pihak ketiga (`THIRD_PARTY_NOTICES.txt`) disertakan.

### Untuk pengguna versi sebelumnya
- Salin **`library\` dan `work\` saja** dari versi lama, **bukan `gui_settings.json`**: isinya berisi path lengkap
  ke folder versi lama, sehingga versi baru diam-diam tetap memakai library & folder hasil versi lama.
  (README 0.0.1/0.0.2 menyarankan menyalinnya — itu keliru.)
- Library dari **0.0.1** bisa langsung dipakai. Library yang dibuat **0.0.2** sebaiknya dibuat ulang (pilihan base
  bisa beda). Setelah itu klik "Bangun / perbarui library" sekali untuk menambah face BC7 sebagai donor rambut
  (hanya face itu yang diproses).

### Rilis & pengemasan
- Rebranding ke **Okarin Face Generator**: judul jendela, `OkarinFaceGenerator.exe` /
  `OkarinFaceGeneratorWorker.exe`, folder rilis `released\OkarinFaceGenerator-v<versi>\`.
- README publik baru (fitur 0.0.3, cara update yang benar, batasan, disclaimer: tool fan tak resmi, bukan dari KONAMI).
- `THIRD_PARTY_NOTICES.txt` + folder `licenses\` (teks lisensi paket yang dibundel, termasuk LGPL-3.0 untuk Qt/PySide6
  yang tidak disertakan wheel-nya).
- Skrip build memastikan kedua exe ada dengan nama yang dipanggil GUI (nama beda = semua langkah gagal di exe).

### Penghapus berewok baru: batas foto–base tidak lagi kelihatan
- Laporan pengguna: batas antara foto dan tekstur base terlihat jelas (foto 302214028, base 125081).
- Penyebab: base berjenggot lebat; penghapus lama menarik warna jenggot ke warna pipi → kulit **berbintil kemerahan
  dengan garis terang di tepi bekas jenggot**. Bagian tengah tertutup foto, pipi samping & bawah rahang tidak → batas.
- `beard.remove` baru: jenggot dideteksi dari **warna saja** (lebih gelap/abu-abu dari pipi, bukan lebih merah —
  alpha tidak dipakai karena putih penuh di sebagian base), lalu **diisi ulang dari kulit bersih di sekitarnya**
  (`beard.push_pull`, isian halus yang menyambung tepat di batas) + 25% detail halus asli. Sumber isian hanya kulit
  bersih (rambut, alis, bibir, mulut dikecualikan) — versi pertama tanpa ini membuat kotak coklat pada base ber-alpha putih.
- Base tanpa jenggot kini dibiarkan seperti aslinya (penghapus lama ikut meratakan & memucatkan area itu).
- Diuji: 4 base (jenggot lebat, tanpa jenggot, berewok tipis, bersih) + foto pengguna (pipi samping/rahang halus,
  tanpa bintil) + Ronaldo 6 foto (tanpa regresi). Kuas "Kulit base" di editor ikut mendapat base yang lebih bersih.

### 20 slider bentuk rinci
- Permintaan pengguna: bentuk wajah disetel lewat slider yang lebih rinci (mis. bibir atas dan bawah terpisah).
- Baru (total 56 slider wajah + 3 kepala): bibir atas/bawah naik-turun & maju-mundur, puncak bibir atas (cupid's bow),
  garis pertemuan bibir; kelopak atas/bawah, sudut dalam mata naik-turun & ke luar-tengah, sudut luar mata melebar;
  ujung dalam alis, lengkung alis, jarak antar alis; cuping hidung naik-turun; cekungan bawah tulang pipi;
  lebar sudut rahang, garis rahang bawah naik-turun; tinggi dahi, kemiringan dahi atas. Label EN ikut.
- **Rentang per slider** (`shape.LIMIT_MM`, `shape.limit`): fitur kecil ±3–8 mm (±10 mm membuat mulut terbuka /
  mata tertutup saat diuji); slider lama tetap ±10 mm. GUI dan pipeline memakai batas yang sama.
- Diuji: tiap slider baru dirender pada −batas / 0 / +batas (depan atau samping) — semua bergerak halus.

### Donor rambut dari face BC7
- Temuan: ±1.900 face (15% library) dibuang karena tekstur wajahnya BC7 — termasuk wajah Ronaldo asli (4522).
- Face itu kini diindeks sebagai **donor rambut saja** (`no_base`; `library.load(..., donors=True)`): base tetap
  hanya DXT5 karena tekstur base ditulis ulang. Indeks ulang hanya memproses face yang dulu terbuang (±4 menit):
  1.655 face masuk, 777 di antaranya UV template (bisa donor). Pilih rambut manual ikut menampilkannya.
- Transplantasi rambut dari donor BC7 diuji (rambut 4522 pada wajah Ronaldo: jauh lebih mirip).
- Temuan berikutnya: rambut Ronaldo asli hanya ber-IoU 0,53 (kandidat teratas 0,64) — penilaian rambut dari siluet
  depan saja tidak cukup; perlu siluet samping / volume atas / tekstur fade.

### Dikembalikan: kamera samping dikunci hidung+telinga & geser telinga
- Laporan pengguna: hasil "tambah aneh". Perbandingan 3 varian dengan foto yang sama (A: sebelum rahang/telinga,
  B: kemiringan bebas + garis bawah rahang, C: dikunci hidung+telinga) menunjukkan C meratakan tulang alis & dahi
  dan membuat area mata 45° "meleleh": profil dipaksa dikoreksi sampai ±15 mm dan koreksinya tidak tuntas
  (selisih akhir 2,2 mm vs 0,8 mm). Angka ukur membaik, tampilan memburuk.
- Dipakai **varian B**: kemiringan kepala foto samping kembali dicari bebas dari profil; garis bawah rahang
  (`silhouette.underjaw_corrections`) tetap; geser telinga dan `anchored_profile_camera` / `ear_offset` dihapus.
  Hasil uji identik dengan varian B (15/15 file). `shape.head_field` tetap membaca `ear_shift` lama supaya
  build yang sempat dibuat versi C tetap tampil benar di viewport.
- Pelajaran: penilaian visual tetap penentu; alat ukur `dev\` hanya pendukung.
- Analisis bersama pengguna: kemiripan dibatasi base (bagian tanpa "pegangan" foto tetap milik base: tengkorak,
  telinga, rongga mata), kedalaman MediaPipe adalah tebakan statistik, dan faktor kemiripan terbesar yang belum
  bagus adalah rambut, mata, dan pemilihan base. Rekonstruksi 3D berbasis AI (FLAME/DECA) dicatat sebagai opsi besar.

### Perbaikan library: pilihan base sama lagi dengan 0.0.1 (opsi A)
- Masalah 0.0.2: render landmark di indeks memakai rasterizer cepat → landmark bergeser ±0,4 px → base yang skornya
  hampir seri bisa bertukar urutan (contoh foto 302214028: 0.0.1 base 125081, 0.0.2 base 135079).
- Perbaikan: render landmark di `library.py` kembali ke rasterizer lama (persis). Siluet rambut tetap cepat, jumlah
  proses tetap mengikuti CPU.
- Bukti (600 face sampel): **498/498 rekaman identik byte-per-byte** dengan library buatan exe 0.0.1 (landmark &
  warna kulit) → peringkat base sama persis dengan 0.0.1. Library buatan 0.0.2: 0/498 identik.
- Kecepatan 600 face: 0.0.1 89 s, 0.0.2 33 s, sekarang **63 s** (±1,4× lebih cepat dari 0.0.1; ±22 menit untuk 12.700 face).
- Catatan: indeks rambut (siluet) masih versi cepat — urutan donor rambut bisa sedikit berbeda dari 0.0.1
  (IoU siluet 0,97). Library yang dibuat exe 0.0.2 perlu dibuat ulang, atau salin library 0.0.1.

### Rahang–leher, telinga, dan kemiringan kepala foto samping
- Temuan penting: kemiringan kepala foto samping (±11°) yang dicari dari garis profil **bukan pose** — dengan
  kemiringan 0° tinggi telinga pas (selisih ~1 mm), dengan 11° meleset 22 mm. Pencarian kemiringan dari profil
  menyembunyikan bentuk asli (dahi lebih miring ke belakang, dagu lebih maju).
- Kamera foto samping kini **dikunci hidung + telinga** (`silhouette.anchored_profile_camera`): kemiringan dari arah
  hidung→telinga, skala ±10% dari foto depan (anggapan: sesi foto sama). Telinga tak terdeteksi → kepala lurus.
  Dipakai juga untuk tekstur dan semua alat ukur `dev\`.
- **Garis bawah rahang** (dagu → leher) dari foto samping: per kolom, batas bawah kulit sebelum celah di bawah rahang
  (`silhouette.underjaw_corrections`).
- **Posisi telinga**: tepi belakang telinga di foto (tonjolan kulit ke arah rambut) vs telinga model; geseran
  maju/mundur & naik/turun langsung pada telinga (`shape.ear_weight`, `cache['ear_shift']`, ikut slider & viewport).
  Dibatasi 12 mm (terukur 20–30 mm; sebagian mungkin skala kamera, dan geseran besar menarik kulit pangkal telinga).
- Alat ukur baru `dev\side_eval.py` (celah bawah rahang & error telinga).
- Hasil Ronaldo (diukur dengan kamera terkunci): profil samping 8,5/10,1 → **4,4/4,1 mm**; bawah rahang
  3,2/12,9 → **1,8/1,5 mm**; telinga 20/38 → **8,8/4,8 mm**; garis 45° tetap ±1,5 mm.
- Belum: pita gelap cambang di pipi dekat telinga (tekstur foto samping).

### Alis ganda & belang antar foto
- Laporan pengguna: alis jadi double, tekstur masih berantakan, tampak samping beda dengan foto.
- Penyebab alis ganda: warna foto depan dan foto 45° **dirata-rata** di area alis/mata; posisi keduanya selisih
  beberapa mm → dua alis. Perbaikan (`texproj.project`):
  - bobot antar foto hampir "pemenang ambil semua" (facing^12, sebelumnya ^3) dan foto utama diprioritaskan (×4);
  - dalam ±1–2,4 cm dari titik alis & mata **hanya foto utama** yang mengisi (`texproj.FEATURES`);
  - warna tiap foto berikutnya disamakan **lokal** (perbedaan cahaya frekuensi rendah di area tumpang-tindih),
    dibatasi ±25 supaya tepi kerah baju tidak membuat bercak; kulit leher dari segmentasi dikikis menjauhi kerah.
- Tampak samping: dibandingkan lewat kamera foto yang sama, profil jidat–dagu selisih 1,2–2,8 mm. Perbedaan yang
  terlihat di preview berasal dari: kepala di foto samping mendongak ~11° (preview tegak), telinga model ±1,5 cm
  lebih ke depan (bentuk tengkorak base), garis bawah rahang → leher belum ikut dibentuk, dan garis rambut donor.
- Catatan alat ukur: `texture_eval` membandingkan tiap sudut dengan fotonya sendiri, jadi penyamaan warna antar
  foto (lebih rata) justru menaikkan angkanya (7,1 → 7,9); dinilai lewat render.

### Tekstur multi-foto lebih rapi
- Laporan pengguna: tekstur Ronaldo (6 sudut) masih berantakan, pipi kiri/kanan tidak terpakai.
- Penyebab: area foto dibatasi oval landmark + pita dahi tetap (pipi dekat telinga, cambang, rahang, leher tetap
  kulit base → garis gelap melengkung di pipi); foto samping 90° tidak dipakai untuk tekstur; warna tiap foto
  disamakan ke base sendiri-sendiri (belang antar foto).
- Perbaikan (`texproj.py`, `fit.side_views`):
  - area foto = **segmentasi kulit wajah** (pipi sampai telinga, dahi sampai garis rambut asli) ∪ oval landmark
    (berewok tetap ikut), dikurangi rambut; default "Batas dahi" jadi 40 (batas atas saja);
  - foto ¾ dan samping juga mengisi **leher bagian atas** (memudar di bawah rahang) → garis di rahang hilang;
  - **foto samping 90° ikut mengisi tekstur** lewat kamera yang ditemukan untuk siluet;
  - warna tiap foto berikutnya **disamakan dulu ke foto sebelumnya** di area yang sama, lalu hasil gabungan
    disamakan ke kulit base sekali.
- Alat ukur baru `dev\texture_eval.py`: model bertekstur dilihat dari kamera tiap foto, selisih warna (ΔE) di kulit wajah.
- Hasil Ronaldo 6 foto: ΔE rata-rata **8,1 → 5,7** (depan 6,5 → 5,0; samping kiri 9,7 → 5,1; samping kanan 11,1 → 6,7).
  Satu foto (stock): 12,7 → 10,1.

### Lembar foto & foto utama otomatis
- Laporan pengguna: hasil Ronaldo "jauh dari memuaskan", generate memakai foto menyamping. Penyebab: yang
  dimasukkan **satu gambar lembar 6 sudut**; MediaPipe membaca satu wajah saja (45° kanan) dan itu jadi foto utama,
  sehingga multi-foto & siluet tidak terpakai.
- Baru langkah **`fit.py prep`** (jalan otomatis saat foto ditambahkan di GUI, ±4 detik):
  - lembar foto (beberapa kepala dalam satu gambar) dipotong jadi satu foto per kepala (`silhouette.split_sheet`,
    potongan disimpan di `work\photos\`);
  - tiap foto diberi label di daftar: depan / ¾ kiri / ¾ kanan / samping kiri / samping kanan / belakang (diabaikan);
  - foto yang paling lurus menghadap kamera otomatis jadi **★ utama** (kecuali pengguna memilih sendiri lewat "Jadikan utama").
- Uji GUI dengan lembar Ronaldo (1 file): terpotong 6, foto depan jadi utama, semua sudut terpakai,
  selisih garis luar 3,5 → 0,8 mm, miniface foto memakai foto depan.
- Catatan analisis 0.0.1 vs 0.0.2 (laporan "hasil 0.0.2 lebih jelek"): foto yang dibandingkan berbeda; dengan foto
  sama, kode 0.0.2 + library 0.0.1 memilih base yang sama dengan 0.0.1. Library yang diindeks 0.0.2 bisa membalik
  urutan base yang skornya hampir seri (contoh: 125081 vs 135079, selisih skor 1%). Belum diubah — menunggu keputusan.

### Fit siluet multi-sudut
- Sampel uji: 6 foto Ronaldo (depan, 45° kiri/kanan, 90° kiri/kanan, belakang) di `dev\samples\ronaldo\`
  (tidak masuk git). Alat ukur di `dev\`: `outline_eval.py` (selisih garis luar per foto, mm + gambar),
  `profile_eval.py` (profil jidat–dagu per daerah), `compare_views.py` (foto vs model di sudut yang sama).
- Analisis awal: MediaPipe hanya membaca foto depan & 45°; 90° dan belakang tidak. Profil tengah sudah dekat
  (±1,5 mm setelah koreksi kepala mendongak ~9°); selisih terbesar di garis pipi/rahang (terlalu lebar/bulat).
- Baru `silhouette.py`: garis luar wajah di foto ¾ (pipi/rahang sisi jauh) dan foto samping 90° (profil
  jidat → hidung → bibir → dagu) dibandingkan dengan model lewat kamera foto itu; selisihnya dibagikan ke
  landmark terdekat (`fit.fit_outlines`, 3 putaran). Format fitcache, slider, viewport GUI tidak berubah.
  - Foto tambahan dikenali otomatis: depan / ¾ / samping / belakang (belakang diabaikan untuk bentuk).
  - Kamera foto samping dicari otomatis (kemiringan kepala, skala, posisi hidung).
  - Kamera foto ¾ dihitung sekali dari landmark mata/hidung/mulut (bukan kontur): versi pertama menghitung
    ulang tiap putaran sehingga pipi satu sisi menyempit dan sisi lain melebar — diperbaiki.
- Hasil (base 113528, selisih garis luar rata-rata): **3,5 mm → 2,0 mm** dengan 6 foto
  (45° kiri 2,7 → 1,5; 45° kanan 2,7 → 1,4; 90° kiri 4,2 → 2,5; 90° kanan 4,3 → 2,5).
  Dengan foto depan + ¾ saja: garis ¾ 2,7 → 1,2 mm, profil tengah tidak berubah (1,5 mm).
- Teks GUI, terjemahan EN, dan tips foto di README pengguna menyebut foto samping 90°.
- Belum: foto samping belum dipakai untuk tekstur; kemiringan kepala di foto samping diasumsikan pose, bukan bentuk.

## 0.0.2-beta — 2026-11-13

### Indeks library lebih cepat (opsi hybrid)
- Kode kini disimpan di **git** (lokal). Checkpoint sebelum perubahan ini: tag `v0.0.1-beta`
  (kembali ke sana: `git checkout v0.0.1-beta -- .`). Data pengguna (`library\`, `work\`, `HASIL\`, `.venv`) tidak ikut git.
- Analisis: ±85% waktu indeks habis di rasterizer software (`raster.rasterize`, loop Python per segitiga);
  MediaPipe hanya 16 ms per face. Indeks hanya memakai 4 proses di CPU 6 core / 12 thread.
- **Rasterizer cepat** `raster.rasterize_fast` (OpenCV, urutan jauh→dekat) dipakai **hanya untuk indeks**
  (render landmark di `library.py`, siluet rambut di `hairmatch.py`). Semua yang menghasilkan file game
  (fit bentuk, tekstur, preview, miniface) tetap memakai rasterizer lama yang sudah teruji.
- Jumlah proses indeks mengikuti CPU (`library.default_workers()`: thread − 1, maks. 8; di atas 8 tidak lebih cepat).
- Hasil uji (600 face sampel, kode lama vs baru):
  - waktu 89 s → 33 s (**2,7× lebih cepat**; perkiraan 12.692 face: ±31 menit → ±12 menit);
  - landmark bergeser rata-rata 0,42 px dari 768 px; siluet rambut IoU 0,972; base template sama (409/498);
  - peringkat base #1 dan rambut #1 **sama** di 5 foto uji;
  - face yang dibuat dengan kode lama vs baru: **19 dari 19 file identik byte per byte** (hasil di game tidak berubah).
- Self-check di `raster.py` (`python raster.py`).

## 0.0.1-beta — 2026-11-13 (rilis pertama)

### Rilis & pengemasan
- Exe Windows (PyInstaller, satu folder): `FaceBuilder.exe` (GUI) + `FaceBuilderWorker.exe` (langkah
  pipeline, dijalankan otomatis oleh GUI). Tidak perlu Python di komputer pengguna.
- Lingkungan build terpisah `.venv-build` (PySide6 6.12.0, mediapipe 1.2.3, PyInstaller 6.22.3); `.venv` dev tidak diubah.
- Skrip rilis `packaging\build_release.py` + spec `packaging\facebuilder.spec`; hasil di `released\`, build sementara di `_build\`.
- Data pengguna (`work\`, `library\`, `HASIL\`, `gui_settings.json`) dibuat di samping exe.
- Referensi UV template disimpan sebagai `models\template_uv.npy` (hanya koordinat UV), jadi rilis tidak
  membawa file face Konami (`samples\00000`).
- Nomor versi di `version.py`, tampil di judul jendela.
- Pesan jelas bila library base masih kosong (arahkan ke tab 07 Pengaturan).

### Tahap 14 — Perbaikan bug, kualitas tekstur, bahasa, tab Pengaturan
- Bug: jendela/preview memanjang sendiri tiap kali di-resize (label preview meminta ukuran gambarnya) — diperbaiki.
- Bug: grid "Pilih manual" lambat — thumbnail dirender di beberapa proses paralel (±4× lebih cepat, UI tidak macet).
- Tekstur: **sambungan halus otomatis** — selisih warna di tepi foto (dahi, rahang, sisi pipi) dikoreksi
  secara lokal + multi-band blending (detail base tidak tembus). Slider "Sambungan halus otomatis (%)", default 100.
  Dua percobaan awal (koreksi global) justru membuat alis/mata belang, tidak dipakai.
- Bahasa **Indonesia / English** (`lang.py`), dipilih di tab 07; aplikasi menawarkan mulai ulang.
- Tab baru **07 PENGATURAN**: Python, library, bahasa, sumber base (dulu tersembunyi di bawah tab 06).

### Tahap 13 — Slider rambut tambahan, tema, picker grid, miniface foto, sumber base
- 7 slider bentuk rambut baru: panjang poni, panjang belakang, panjang samping/cambang, belahan kiri-kanan,
  sisir depan/belakang, belakang menonjol, berantakan. 2 slider warna: kontras rambut, uban.
- Bug: warna rambut ikut mewarnai dahi/mata. Area rambut di tekstur wajah sekarang dihitung dari
  alpha × "lebih gelap/abu-abu dari kulit pipi" (`texproj.hair_weight`), sama di pipeline dan viewport 3D.
- Tema warna aksen **#e63c9c**, gaya UI dirapikan (slider, scrollbar, daftar, dropdown, tab).
- Pilih manual: mode **List / Grid** dengan thumbnail.
- Miniface bisa dari **render sistem** atau **potongan foto asli** (latar dihapus dengan segmentasi MediaPipe,
  dibingkai seperti miniface PES); dipilih di tab Preview, dipakai saat Export (`export.py --mini`).
- **Sumber base** bisa diatur: banyak folder, centang, urutan prioritas, tombol "Bangun / perbarui library".
  Library sekarang dikunci per folder (bukan per ID), file lama dikonversi (cadangan `library\*.bak`).

### Tahap 12 — Reset per slider, multi-foto
- Tombol reset ↺ di setiap slider.
- Beberapa foto sekaligus: foto utama (depan) + foto ¾ kiri/kanan menambah kedalaman bentuk dan tekstur sisi wajah.
  Uji ground truth: error x/y turun jelas, z sekitar 6%.

### Tahap 11 — Slider rambut & warna rambut
- Slider bentuk rambut (panjang, volume, jambul, poni, samping, skala) dan warna rambut (kecerahan, saturasi, hue),
  langsung terlihat di 3D; tekstur rambut yang diwarnai ditulis sebagai DXT5.

### Tahap 10 — Editor tekstur, bandingkan foto, pilih base manual
- Editor tekstur ala Photoshop: stamp/clone (Alt+klik), haluskan, kuas warna + pipet, kulit base, kembalikan;
  undo/redo, zoom/geser. Disimpan sebagai layer dan ikut saat TERAPKAN.
- Mode bandingkan foto (tumpuk / berdampingan) lewat kamera foto.
- Pilih base / rambut manual dari seluruh library (cari ID, pratinjau) atau dari folder mana pun.

### Tahap 9 — Slider bentuk + viewport 3D langsung
- 39 slider bentuk wajah (mm) + kepala/telinga, re-solve cepat (`LiveShaper`), viewport OpenGL langsung
  di samping slider. Slider tambahan sesuai permintaan (mis. pipi tebal ke depan).
- Opsi tekstur: warna kulit ikut base, hapus bayangan, kehalusan sambungan, batas dahi/sisi, warna kulit keseluruhan.

### Tahap 8 — GUI "Face Builder"
- Aplikasi PySide6: Foto → Generate → Preview → Pasang. Pipeline berjalan sebagai subprocess (jendela tetap responsif).
- Bug: "donor and target UV layouts differ" — donor rambut dibatasi ke base template UV, fallback rambut bawaan base.
- Dipindah ke folder tetap `I:\File Editing\Aplikasi PES\Okarin Face Generator`.

### Tahap 7 — Miniface, preview, export & install
- Render miniface 180×180 DXT5 (latar transparan, framing seperti PES) dan preview 3 sudut.
- Export ke struktur cpk Sider + ZIP; install langsung ke `livecpk\faces` dengan cadangan `<ID>.bak`; restore.

### Tahap 6 — Rambut dari foto
- Segmentasi rambut foto (MediaPipe selfie_multiclass), peringkat donor rambut (siluet + warna), transplantasi
  mesh & tekstur rambut antar base dengan layout UV sama.

### Tahap 5 — Posisi bola mata
- Offset bola mata di `face_diff.bin` mengikuti bentuk baru (diuji arah sumbu di game).

### Tahap 4 — Base otomatis dari library
- Indeks ±12.700 face (landmark + warna kulit), peringkat base termirip foto; ID tujuan tidak dipakai sebagai base.

### Tahap 3 — Hapus berewok base
- Area janggut/kumis base diganti warna kulit pipi (tekstur + normal map).

### Tahap 2 — Landmark & tekstur
- MediaPipe FaceLandmarker (468 titik) di venv khusus; back-projection ke mesh, deformasi RBF dengan pin leher/tengkorak.
- Proyeksi foto ke `face_bsm_alp` (kamera affine, z-buffer, masker oval wajah, penyesuaian warna kulit).
- Bug: tekstur hitam/rusak di game — penyebabnya alpha premultiplied saat resize dan urutan mip; diperbaiki.

### Tahap 1 — Format file PES 2021
- Baca/tulis FMDL, FPK, FTEX (DXT1/DXT5/BC5/BC7); retarget ID path tekstur.
- Bug: tekstur tidak muncul (path masih ke ID lama) — diperbaiki dengan retarget. Diuji di game.
