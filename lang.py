"""GUI language (Indonesian source strings, English table). install('en') once before the
window is built; translate(widget) after building a window or dialog. Text set later through
setText / showMessage / message boxes / file dialogs / combo items is translated on the way in.
Unknown strings (paths, numbers, pipeline log lines) pass through unchanged."""
import re

LANG = 'id'
NAMES = {'id': 'Bahasa Indonesia', 'en': 'English'}

EN = {
    'Tarik & lepas foto wajah di sini (boleh beberapa sekaligus)\nfoto depan + foto ¾ / samping 90° · jpg / png / webp':
        'Drag & drop face photos here (several at once is fine)\nfront photo + ¾ / 90° side photos · jpg / png / webp',
    '01  FOTO': '01  PHOTO', '02  GENERATE': '02  GENERATE', '03  BENTUK && TEKSTUR': '03  SHAPE && TEXTURE',
    '04  EDIT TEKSTUR': '04  EDIT TEXTURE', '05  PREVIEW': '05  PREVIEW', '06  PASANG KE GAME': '06  INSTALL TO GAME', '07  PENGATURAN': '07  SETTINGS',
    'Python, library, sumber base dan bahasa ada di tab 07 PENGATURAN.':
        'Python, library, base sources and language are in tab 07 SETTINGS.',
    'Siap. Tambahkan foto depan untuk memulai.': 'Ready. Add a front photo to start.',
    'Tambah foto…': 'Add photos…', 'Jadikan utama': 'Make main', 'Hapus foto': 'Remove photo',
    'Foto utama (★, depan) dipakai untuk memilih base & rambut dan untuk Bandingkan. Foto tambahan: ¾ (±30–60°) '
    'kiri/kanan dan samping 90° kiri/kanan. Foto ¾ ikut membentuk pipi & rahang dan memberi tekstur sisi wajah; '
    'foto samping 90° untuk tekstur dan Bandingkan. Foto belakang diabaikan.':
        'The main photo (★, front) picks the base & hair and is used by Compare. Extra photos: ¾ (±30–60°) '
        'left/right and 90° side views. ¾ photos shape the cheeks & jaw and texture the sides; 90° side photos give '
        'texture and Compare. Back views are ignored.',
    'Lanjut ke Generate →': 'Continue to Generate →', 'Nama': 'Name', 'ID': 'ID',
    'Satu klik: memilih base dan rambut paling mirip dari library, membentuk mesh mengikuti 468 titik wajah, '
    'memproyeksikan foto ke tekstur, menghapus berewok base, menggeser bola mata, lalu merender preview.':
        'One click: picks the most similar base and hair from the library, shapes the mesh to 468 face points, '
        'projects the photo onto the texture, removes the base\'s beard, moves the eyeballs, then renders a preview.',
    '⚡  BUAT FACE OTOMATIS': '⚡  CREATE FACE AUTOMATICALLY', 'Generate ulang dengan pilihan ini': 'Regenerate with this choice',
    'NEXT ›  base berikutnya': 'NEXT ›  next base',
    'Otomatis: 5 kandidat terbaik dari library. Manual: cari ID di seluruh library (dengan pratinjau) atau ambil '
    'folder face mana pun, lalu Generate ulang.':
        'Automatic: the 5 best candidates from the library. Manual: search any ID in the whole library (with '
        'preview) or take any face folder, then regenerate.',
    'Pilih base face': 'Choose base face', 'Pilih rambut (donor)': 'Choose hair (donor)',
    'Bentuk & warna kulit langsung terlihat di 3D. Pengaturan "Penempelan foto" dan file final dibuat ulang saat '
    'TERAPKAN (base & rambut yang sedang dipilih).':
        'Shape & skin color show live in 3D. "Photo projection" settings and the final files are rebuilt on '
        'APPLY (with the currently selected base & hair).',
    'Bentuk': 'Shape', 'Tekstur': 'Texture', 'Rambut': 'Hair',
    'Tekstur yang diedit': 'Texture to edit', 'Wajah (face_bsm_alp)': 'Face (face_bsm_alp)',
    'Warna mata / iris (diterapkan saat TERAPKAN)': 'Eye / iris color (applied on APPLY)',
    'Tutup mulut terbuka & netralkan senyum di foto': 'Close an open mouth & relax a smile in the photo',
    'Kekuatan warna iris (%)': 'Iris color strength (%)', 'Kecerahan iris (%)': 'Iris brightness (%)',
    'Pilih warna iris': 'Pick iris color', 'Warna iris': 'Iris color', 'Preset…': 'Preset…',
    'Coklat tua': 'Dark brown', 'Coklat': 'Brown', 'Hazel': 'Hazel', 'Hijau': 'Green', 'Biru': 'Blue',
    'Abu-abu': 'Grey', 'Hitam': 'Black', 'Pratinjau mata muncul setelah Generate.': 'The eye preview appears after Generate.',
    'Bola mata digambar game dari tekstur mata di folder face; tidak tampil di 3D di atas. Game mungkin juga memakai warna mata dari data pemain: cek hasilnya di game.':
        "The game draws the eyeballs from the eye texture in the face folder; they are not in the 3D view above. The game may also apply the player's own eye color: check the result in game.",
    'Bentuk kumis & jenggot 3D (mm)': '3D moustache & beard shape (mm)', 'Kumis tebal': 'Moustache thickness',
    'Kumis panjang (turun)': 'Moustache length (down)', 'Jenggot tebal': 'Beard thickness',
    'Jenggot panjang (turun)': 'Beard length (down)', 'Kumis & jenggot maju/mundur': 'Moustache & beard forward/back',
    'Rambut: satu titik tekstur dipakai banyak helai sekaligus, jadi cat berlaku untuk semua helai dengan pola itu (mis. warnai sisi ujung helai = ujung semua rambut). Bila kumis / jenggot 3D dipakai, separuh kanan atlas adalah salinan khusus kumis & jenggot.':
        'Hair: one texture spot is used by many strands at once, so paint applies to every strand with that pattern (e.g. paint the tip side = the tips of all the hair). With a 3D moustache / beard kept, the right half of the atlas is their own copy.',
    'Seret = putar · roda mouse = zoom · klik ganda = tampak depan.': 'Drag = rotate · mouse wheel = zoom · double-click = front view.',
    'TERAPKAN': 'APPLY', 'Reset bentuk': 'Reset shape', 'Reset tekstur': 'Reset texture',
    'Transparansi foto di atas model': 'Photo opacity over the model', 'Alat': 'Tool', 'Kuas': 'Brush',
    'Warna kuas': 'Brush color', 'Hapus semua editan': 'Clear all edits', 'Tampilkan seluruh tekstur': 'Fit whole texture',
    'SIMPAN EDITAN': 'SAVE EDITS',
    'Stamp: Alt+klik titik sumber, lalu sapukan di area yang cacat. Kuas warna: Alt+klik = pipet. Kulit base: hapus '
    'foto di area itu. Kembalikan: hapus editan. Klik kanan/tengah + seret = geser, roda = zoom, [ ] = ukuran kuas, '
    'Ctrl+Z / Ctrl+Y. Editan ikut dipakai saat TERAPKAN bentuk.':
        'Stamp: Alt+click the source point, then paint over the flawed area. Color brush: Alt+click = eyedropper. '
        'Base skin: removes the photo there. Restore: removes edits. Right/middle-drag = pan, wheel = zoom, '
        '[ ] = brush size, Ctrl+Z / Ctrl+Y. Edits are kept when you APPLY shape changes.',
    'Editan belum disimpan: klik SIMPAN EDITAN (atau TERAPKAN / EXPORT).': 'Edits not saved yet: click SAVE EDITS (or APPLY / EXPORT).',
    'Penempelan foto (diterapkan saat TERAPKAN)': 'Photo projection (applied on APPLY)',
    'Hapus bayangan foto (%)': 'Remove photo shading (%)', 'Hapus bayangan dari bentuk 3D (%)': 'Remove shading cast by the 3D shape (%)', 'Mengelompokkan donor rambut & jenggot': 'Grouping hair & beard donors', 'Membuat preset jenggot': 'Making beard presets', 'Membaca warna rambut donor': 'Reading donor hair colours', 'Membaca rambut donor seperti foto': 'Reading donor hair as in a photo', 'Mengindeks jenggot 3D': 'Indexing 3D beards', 'Semua kategori': 'All categories', 'Botak': 'Bald', 'Cepak / buzz': 'Buzz cut', 'Pendek': 'Short', 'Sedang': 'Medium', 'Panjang': 'Long', 'Keriting / kepang / gimbal': 'Curly / braids / dreadlocks', 'Tanpa jenggot 3D': 'No 3D beard', 'Kumis': 'Moustache', 'Kambing': 'Goatee', 'Jenggot pendek': 'Short beard', 'Jenggot penuh': 'Full beard', 'Jenggot panjang': 'Long beard', 'Koreksi kategori…': 'Correct category…', 'Kategori': 'Category', 'Kategori ditebak otomatis; bila salah untuk base terpilih, koreksi di sini (tersimpan).': 'Categories are automatic estimates; if one is wrong for the selected base, correct it here (kept).', 'Jenis rambut': 'Hair type', 'Panjang rambut': 'Hair length', 'Pendek / cepak': 'Short / buzz', 'Kandidat rambut: klik untuk langsung memasangnya (warna ikut foto). Wajah dari generate terakhir dipakai lagi, jadi cepat.': 'Hair candidates: click one to put it on right away (colour matched to the photo). The face of the last generate is reused, so it is quick.', 'Tunggu proses yang sedang berjalan selesai dulu.': 'Wait for the running step to finish first.', 'Mengganti rambut': 'Changing the hair', 'Bola mata sendiri (warna iris penuh di game; mata menatap lurus, tidak melirik)': 'Own eyeballs (full iris colour in game; eyes look straight ahead, they do not move)', 'Wajah membawa bola mata sendiri seperti face patch: seluruh iris memakai warna di atas. Tanpa ini game memakai bola matanya sendiri dan hanya pinggiran iris yang ikut warna; tengahnya dari data pemain (Edit).': 'The face carries eyeballs of its own like patch faces: the whole iris takes the colour above. Without it the game uses its own eyeballs and only the iris rim takes the colour; the centre comes from the player data (Edit).', '  ·  ⚠ dahi menonjol (bisa tampak di atas rambut tipis)': '  ·  ⚠ forehead point (may show above thin hair)', 'Kekuatan warna pilihan (%)': 'Colour of choice strength (%)', 'Warna pilihan': 'Colour of choice', 'Pilih warna (cat rambut)': 'Pick a colour (hair dye)', 'Perubahan yang belum diterapkan dipakai dulu, lalu export.': 'Applying the changes not yet applied first, then exporting.', 'Panjang (terurai / diikat / ke belakang)': 'Long (loose / tied / slicked back)', 'Rambut panjang yang diikat atau disisir ke belakang terlihat pendek dari depan: pilih panjangnya lalu klik BUAT FACE OTOMATIS lagi.': 'Long hair that is tied or slicked back looks short from the front: choose its length and click CREATE FACE AUTOMATICALLY again.', 'Otomatis (dari foto)': 'Automatic (from the photo)', 'Lurus / bergelombang': 'Straight / wavy', 'Keriting / kepang / gimbal': 'Curly / braids / dreadlocks', 'Bila rambut foto terbaca salah (mis. gimbal terbaca lurus), pilih jenisnya lalu klik BUAT FACE OTOMATIS lagi.': 'If the photo\'s hair type is read wrong (e.g. dreadlocks read as straight), choose it and click CREATE FACE AUTOMATICALLY again.', 'Geser (Grab)': 'Grab', 'Haluskan (Smooth)': 'Smooth', 'Kembungkan (Inflate; Shift = kempiskan)': 'Inflate (Shift = deflate)', 'Kuas': 'Brush', 'Sasaran': 'Target', 'Rambut': 'Hair', 'Semua': 'All', 'Simetri kiri-kanan': 'Left-right symmetry', 'Tampilkan titik': 'Show points', 'Mode sculpt aktif: titik biru = yang bisa digerakkan, pink = yang kena kuas (oranye = sisi simetri). Klik kiri + seret di 3D (paling kuat di tengah, memudar ke tepi; hanya lapisan terdepan). Putar: Alt + seret atau klik tengah; geser tampilan: klik kanan; Ctrl+Z = undo. Disimpan otomatis per ID; dipakai saat TERAPKAN / EXPORT.': 'Sculpt mode on: blue points can be moved, pink ones are under the brush (orange = mirrored side). Left-drag in 3D (strongest in the middle, fading to the edge; front layer only). Orbit: Alt + drag or the middle button; pan: right button; Ctrl+Z = undo. Saved per ID automatically; used on APPLY / EXPORT.', 'Kesalahan': 'Error', 'Terjadi kesalahan di aplikasi. Langkah yang sedang berjalan dihentikan; detail ada di log bawah dan di file gui_errors.log (folder work).': 'Something went wrong in the app. The running step was stopped; details are in the log below and in the file gui_errors.log (work folder).', 'Sculpt rambut 3D (geser titik, seperti Blender)': 'Sculpt 3D hair (move points, like Blender)', 'Mode sculpt': 'Sculpt mode', 'Ukuran kuas': 'Brush size', 'Kekuatan': 'Strength', '↶  Undo sculpt': '↶  Undo sculpt', 'Reset sculpt': 'Reset sculpt', 'Sculpt disimpan; klik TERAPKAN untuk memasukkannya ke file face.': 'Sculpt saved; click APPLY to put it in the face files.', 'Mode sculpt aktif: klik kiri + seret di 3D menggeser titik rambut di dalam lingkaran (paling kuat di tengah, memudar ke tepi; hanya lapisan terdepan). Putar: Alt + seret atau klik tengah; geser tampilan: klik kanan. Disimpan otomatis per ID; dipakai saat TERAPKAN / EXPORT.': 'Sculpt mode on: left-drag in 3D moves the hair points inside the circle (strongest in the middle, fading to the edge; front layer only). Orbit: Alt + drag or the middle button; pan: right button. Saved per ID automatically; used on APPLY / EXPORT.',
    'Pelipis maju & turun (tutup lukisan rambut)': 'Temples forward & down (cover painted hair)', 'Janggut (preset)': 'Beard (preset)', 'Janggut': 'Beard', 'Ketebalan': 'Thickness', 'Tanpa jenggot (kulit bersih)': 'No beard (clean skin)', 'Dari base': 'From base', 'Membuat preset jenggot dari library (sekali saja)': 'Making beard presets from the library (once)', 'Base face ini memakai UV sendiri: preset jenggot tidak pas di sini.': 'This base face has its own UV layout: beard presets do not fit here.', 'Klik salah satu jenggot dari library: jenggot wajah ini diganti, warnanya mengikuti kulit (dan slider Warna kumis & jenggot di tab 03). Ketebalan mengatur kepekatan. Ctrl+Z membatalkan; SIMPAN EDITAN (atau TERAPKAN / EXPORT) memakainya di game.': 'Click one of the library beards: this face\'s beard is replaced and takes the skin\'s colour (and the Moustache & beard colour sliders in tab 03). Thickness sets the density. Ctrl+Z undoes; SAVE EDITS (or APPLY / EXPORT) puts it in the game.',
    'Kekuatan warna base (%)': 'Base color strength (%)', 'Warna kulit ikut base (%)': 'Skin color follows base (%)',
    'Kehalusan sambungan': 'Seam softness', 'Perkecil area foto': 'Shrink photo area', 'Batas dahi (tinggi)': 'Forehead limit (height)',
    'Batas sisi wajah': 'Face side limit', 'Sambungan halus otomatis (%)': 'Automatic seam blending (%)',
    'Hapus kumis & jenggot foto (%)': "Remove the photo's moustache & beard (%)",
    'Leher dari foto, mis. tato leher (%)': 'Neck from the photo, e.g. a neck tattoo (%)',
    'Tempel gambar (tato)': 'Place image (tattoo)', 'Tato (alat Tempel gambar)': 'Tattoo (Place image tool)',
    'Muat gambar tato…': 'Load tattoo image…', 'Ukuran tato': 'Tattoo size', 'Putar tato': 'Tattoo rotation',
    'Lebar tato': 'Tattoo width', 'Tinggi tato': 'Tattoo height',
    'Lengan': 'Arm', 'Kaki': 'Leg', 'KANAN pemain': "player's RIGHT", 'KIRI pemain': "player's LEFT",
    'Tangan KANAN pemain': "Player's RIGHT hand", 'Tangan KIRI pemain': "Player's LEFT hand",
    'Wajah (depan)': 'Face (front)', 'Telinga KANAN pemain': "Player's RIGHT ear", 'Telinga KIRI pemain': "Player's LEFT ear",
    'Leher depan': 'Neck front', 'Leher belakang': 'Neck back', 'Kulit kepala': 'Scalp',
    'Helai rambut': 'Hair strands', 'Salinan kumis & jenggot': 'Moustache & beard copy',
    'Helai rambut (dipakai banyak helai sekaligus)': 'Hair strands (each spot used by many strands)',
    'Tampilkan panduan posisi': 'Show position guide',
    'Dari rambut (hair base)': 'From the hair (hair base)', 'Kumis & jenggot 3D': '3D moustache & beard',
    'Kumis & jenggot terpilih': 'Chosen moustache & beard', 'Pilih kumis & jenggot 3D (donor)': 'Choose a 3D moustache & beard (donor)',
    'Kumis & jenggot 3D diambil dari base ini (kumis / jenggot 3D rambut base diganti). On / off dan warnanya tetap di tab 03 → Rambut.':
        "The 3D moustache & beard come from this base (the hair base's are replaced). On / off and colour stay in tab 03 → Hair.",
    'Jenggot foto sampai rahang & bawah dagu (%)': "Photo's beard onto jaw & under chin (%)",
    'Paksa jenggot tekstur (walau foto terbaca tidak berjenggot)': 'Force a texture beard (even if the photo reads clean-shaven)',
    'Jenggot foto diganti preset library yang paling mirip': "Replace the photo's beard with the closest library preset",
    'Bila foto berjenggot / berkumis, jenggot tekstur Konami dari library yang bentuknya paling mirip dipasang (seperti tab 04 → Janggut). Matikan untuk memakai jenggot hasil lukisan dari foto.':
        "When the photo has a beard / moustache, the library's Konami texture beard of the closest shape is put on (as in tab 04 → Beard). Untick to use the beard painted from the photo.",
    'Biasanya otomatis: kumis / jenggot dibuat di tekstur hanya bila foto berjenggot (dagu / rahang jelas lebih gelap dari pipi). Centang untuk stubble tipis yang tidak terdeteksi.':
        'Normally automatic: a moustache / beard is made on the texture only when the photo has one (chin / jaw clearly darker than the cheeks). Tick for light stubble that is not detected.',
    'Wajah tidak ditemukan di foto utama. Pakai foto wajah dari depan yang jelas dan terang, tanpa kacamata hitam / masker; foto yang dipotong di sekitar kepala paling aman.':
        'No face found in the main photo. Use a clear, well-lit front photo of the face, without sunglasses / mask; a photo cropped around the head is safest.',
    'Tidak ada base yang bisa dipakai di library. Buka tab 07 PENGATURAN lalu klik "Bangun / perbarui library".':
        'No usable base in the library. Open tab 07 SETTINGS and click "Build / update library".',
    'Base ini memakai mesh kepala khusus (bukan template Konami): rambut donor tidak bisa dipindahkan ke base ini, jadi rambut bawaan base yang dipakai. Pilih base lain untuk memakai rambut donor.':
        "This base has its own head mesh (not the Konami template): a donor's hair cannot be moved onto it, so the base's own hair is used. Choose another base to use donor hair.",
    'Tangan & kaki muncul di sini setelah Generate (perlu model lengan / paha di tab 07).':
        'Arms & legs show here after Generate (needs the arm / thigh models, tab 07).',
    'Tekstur': 'Texture', 'Alat': 'Tools', 'Kuas': 'Brush', 'Tato': 'Tattoo', 'Lebar': 'Width', 'Tinggi': 'Height',
    'Putar': 'Rotate', 'Ukuran': 'Size', 'Kekerasan': 'Hardness', '↶  Undo': '↶  Undo', '↷  Redo': '↷  Redo',
    'Lihat seluruh tekstur': 'Fit whole texture', 'Tips dan pintasan': 'Tips and shortcuts',
    'Klik di tekstur atau langsung di model 3D untuk menempel. PNG transparan, atau gambar di latar polos (latar dibuang otomatis).':
        'Click on the texture or right on the 3D model to place. Transparent PNG, or a picture on a plain background (taken out automatically).',
    'Base face terpilih': 'Chosen base face', 'Rambut terpilih': 'Chosen hair',
    'Merender pratinjau…': 'Rendering preview…', 'Pratinjau tidak tersedia': 'No preview',
    'Klik di bagian yang sedang diedit (pilih teksturnya dulu).': 'Click on the part being edited (choose its texture first).',
    'Muat gambar tato dulu.': 'Load a tattoo image first.', 'Tato tidak bisa ditempel di titik itu.': 'The tattoo cannot be placed there.',
    'Kedua kaki (dicerminkan)': 'Both legs (mirrored)', 'Tidak dipakai kaus kaki ini': 'Not used with these socks',
    'Kaus kaki standar': 'Standard socks', 'Kaus kaki pendek': 'Short socks', 'Kaus kaki panjang': 'Long socks',
    'Model kaki di preview & untuk tempel tato; di game mengikuti Panjang Kaus Kaki. Label di tekstur menunjukkan kaki mana yang memakai tiap separuh (dari model game).':
        "Leg model for the preview & tattoo placing; in game it follows the sock length. The labels on the texture show which leg uses each half (from the game's model).",
    'Isi folder Data game, atau folder livecpk patch (berisi common_package.fpk): model dari patch dipakai lebih dulu karena itu yang digambar game.':
        "Set the game Data folder, or the patch's livecpk folder (with common_package.fpk): the patch's models come first, they are what the game draws.",
    'Model kaki di preview & untuk tempel tato. Di game modelnya mengikuti Panjang Kaus Kaki: tato di separuh kiri tekstur tampil di semua varian. Tato kaki per pemain hanya terbaca di game dengan Thighmod.':
        "Leg model for the preview & tattoo placing. In game it follows the sock length: tattoos on the texture's left half show in every variant. Per-player leg tattoos only show in game with Thighmod.",
    '🔗 Lebar-tinggi terkunci': '🔗 Width-height locked', '⛓ Lebar-tinggi bebas': '⛓ Width-height free',
    'Terkunci: lebar dan tinggi berubah bersama (proporsi tetap). Lepas untuk ukuran bebas.': 'Locked: width and height change together (proportion kept). Unlock for any size.',
    'Ulang di belakang (lingkar penuh)': 'Repeat on the back (full ring)',
    'Wajah/leher, lengan, paha: tato depan diulang di sisi belakang, lebar otomatis setengah keliling di titik klik (tinggi mengikuti rasio Lebar/Tinggi), jadi depan & belakang bertemu di samping.':
        'Face/neck, arms, thighs: the front tattoo is repeated on the back, its width set to half the girth at the click (height keeps the Width/Height ratio), so front and back meet at the sides.',
    'PNG transparan, atau gambar di latar polos (warna latar diambil dari tepi gambar dan dibuang otomatis). Klik untuk menempel; Opacity kuas berlaku. Lengan & paha ada di pilihan tekstur di atas.':
        "Transparent PNG, or a picture on a plain background (its colour is read from the picture's border and taken out). Click to place; the brush Opacity applies. Arms & thighs are in the texture choice above.",
    'Gambar tato': 'Tattoo image', 'Gambar (*.png *.jpg *.jpeg *.webp *.bmp)': 'Images (*.png *.jpg *.jpeg *.webp *.bmp)',
    'PNG transparan, atau gambar hitam di latar putih (putih jadi transparan). Klik untuk menempel; Opacity kuas berlaku. Lengan & paha ada di pilihan tekstur di atas.':
        'Transparent PNG, or a black drawing on white (white turns transparent). Click to place; the brush Opacity applies. Arms & thighs are in the texture choice above.',
    'Lengan (arm_bsm) - tato lengan': 'Arms (arm_bsm) - arm tattoos',
    'Model lengan / paha dari data game. Seret = putar, roda = zoom, klik = tempel tato.': "Arm / thigh models from the game data. Drag = rotate, wheel = zoom, click = place tattoo.",
    'Preview perkiraan: tiap panel dibungkus jadi tabung. Untuk model asli, isi folder Data game di tab 07 lalu klik "Ambil model lengan & paha".':
        'Approximate preview: each panel wrapped into a tube. For the real models, set the game Data folder in tab 07 and click "Fetch arm & thigh models".',
    'Folder Data game (model 3D lengan & paha untuk tab 04), mis. Football Life/Data': 'Game Data folder (3D arm & thigh models for tab 04), e.g. Football Life/Data',
    'Ambil model lengan & paha': 'Fetch arm & thigh models', 'Model lengan & paha': 'Arm & thigh models',
    'Ambil model lengan && paha': 'Fetch arm && thigh models',
    'Folder game atau Data-nya (model 3D lengan & paha untuk tab 04), mis. Football Life 2027/Data':
        'Game folder or its Data folder (3D arm & thigh models for tab 04), e.g. Football Life 2027/Data',
    'Model diambil dari patch Sider (yang digambar game):': 'Models taken from the Sider patch (what the game draws):',
    'Tidak ada patch Sider (sider.ini / common_package.fpk) di folder ini: model diambil dari CPK Data bawaan. Bila game memakai patch model, kaki di tab 04 bisa berbeda dari di game (mis. mirror).':
        'No Sider patch (sider.ini / common_package.fpk) in this folder: models taken from the stock Data CPKs. If the game uses a model patch, the legs in tab 04 can differ from the game (e.g. mirrored).',
    'Model diambil dari patch yang dipasang lewat Sider (sider.ini: cpk.root, mis. New Model_Global) karena itu yang digambar game; hanya bila tidak ada, dari CPK di folder Data.':
        'Models come from the patch loaded through Sider (sider.ini: cpk.root, e.g. New Model_Global), as that is what the game draws; only without one, from the Data folder CPKs.',
    'Isi folder Data game dan folder library dulu.': 'Set the game Data folder and the library folder first.',
    'Membaca data game…': 'Reading the game data…',
    'Preview perkiraan: tiap panel dibungkus jadi tabung (model lengan / paha asli ada di data game yang terenkripsi). Seret = putar.':
        "Approximate preview: each panel wrapped into a tube (the real arm / leg models are in the game's encrypted data). Drag = rotate.", 'Paha (thigh_bsm) - perlu Thighmod di game': 'Thighs (thigh_bsm) - needs Thighmod in game',
    'Warna kulit keseluruhan (langsung)': 'Overall skin color (live)', 'Kecerahan': 'Brightness', 'Kontras (%)': 'Contrast (%)',
    'Saturasi (%)': 'Saturation (%)', 'Hangat / dingin': 'Warm / cool',
    'Warna kulit hanya mengubah kulit (area rambut pada masker alpha tidak ikut). Hapus bayangan meratakan '
    'gelap-terang dari lampu foto; naikkan bila wajah tampak belang dengan leher. Kehalusan sambungan melebarkan '
    'gradasi tepi foto.':
        'Skin color only changes skin (painted hair is left out). Remove shading flattens the light and dark from '
        'the photo\'s lighting; raise it if the face looks patchy against the neck. Seam softness widens the photo '
        'edge gradient.',
    'Kecerahan rambut': 'Hair brightness', 'Saturasi rambut': 'Hair saturation', 'Hue / geser warna': 'Hue / color shift',
    'Kontras rambut': 'Hair contrast', 'Uban / abu-abu': 'Grey hair', 'Reset rambut': 'Reset hair',
    'Bentuk & warna langsung terlihat di 3D; file final dibuat saat TERAPKAN. Akar rambut di kulit kepala tetap; '
    'ujung/bagian luar yang paling bergerak. Tekstur rambut yang diwarnai disimpan sebagai DXT5.':
        'Shape & color show live in 3D; the final files are made on APPLY. Roots at the scalp stay put; tips and '
        'outer parts move most. Recolored hair textures are saved as DXT5.',
    'Reset slider ini': 'Reset this slider', 'Belum ada face. Jalankan Generate dulu.': 'No face yet. Run Generate first.',
    'Miniface (menu)': 'Miniface (menu)', 'Pilihan ini dipakai saat EXPORT.': 'This choice is used on EXPORT.',
    'Folder hasil (export)': 'Output folder (export)',
    'Folder cpk Sider (berisi Asset\\…), mis. livecpk\\faces': 'Sider cpk folder (contains Asset\\…), e.g. livecpk\\faces',
    'Install langsung ke game (face lama disimpan sebagai <ID>.bak)': 'Install straight into the game (old face kept as <ID>.bak)',
    'Buka proyek…': 'Open project…', 'tidak ada wajah orang di foto (gambar / desain?)': 'no person\'s face in the photo (a drawing / design?)', 'Jenis rambut di foto tidak terbaca pasti. Bila keriting / bergelombang tebal, pilih Jenis rambut "Keriting" (dan Panjang rambut) lalu klik BUAT FACE OTOMATIS lagi.':
        'The hair type in the photo is not clear. If it is curly / thick wavy, set Hair type to "Curly" (and Hair length), then click CREATE FACE AUTOMATICALLY again.', 'Tandai titik samping…': 'Mark side points…', 'depan lubang telinga': 'front of the ear canal', 'Tandai titik foto samping': 'Mark side photo points',
    'Ulangi': 'Start over', 'Klik:': 'Click:', 'Selesai - klik OK.': 'Done - click OK.',
    'ujung hidung': 'nose tip', 'sudut luar mata': 'outer eye corner', 'bawah dagu': 'under the chin',
    'Pilih dulu foto samping di daftar.': 'Select the side photo in the list first.',
    '(sudut mata: ujung luar mata yang terlihat; bawah dagu: titik terbawah dagu, bukan leher; telinga: tonjolan kecil di depan lubang telinga)':
        '(eye corner: the outer corner of the visible eye; under the chin: the lowest point of the chin, not the neck; ear: the small bump in front of the ear canal)',
    'Untuk foto samping 90°: klik ujung hidung, sudut luar mata, bawah dagu dan depan lubang telinga (urutan bebas). Sudut kamera foto samping (miring kepala, skala) jadi pasti, dan garis profilnya ikut membentuk wajah. Tanpa titik, kamera foto samping dicari otomatis.':
        'For a 90° side photo: click the nose tip, the outer eye corner, under the chin and the front of the ear canal (any order). The side camera (head tilt, scale) is then exact and its profile outline shapes the face too. Without the points the side camera is solved automatically.',
    'Foto utama (★, depan) dipakai untuk memilih base & rambut dan untuk Bandingkan. Foto tambahan: ¾ (±30–60°) kiri/kanan dan samping 90° kiri/kanan. Foto ¾ & samping 90° ikut membentuk profil wajah (dahi, hidung, bibir, dagu) dan memberi tekstur sisi wajah. Foto belakang diabaikan.':
        'Main photo (★, front) picks the base & hair and feeds Compare. Extra photos: ¾ (±30–60°) left/right and 90° side left/right. ¾ & 90° side photos shape the face profile (forehead, nose, lips, chin) and texture the sides. Back views are ignored.',
    'Pembacaan bentuk wajah': 'Face shape reading', 'Bentuk profil dari foto samping 90°': 'Shape profile from 90° side photos',
    'Hidup: garis profil foto samping 90° kiri/kanan ikut membentuk dahi, hidung, bibir, dan dagu secara halus lewat FLAME (kamera otomatis Huber + kompensasi kemiringan kepala, atau dikunci manual lewat Tandai titik samping). Mati: foto samping hanya untuk tekstur dan Bandingkan.':
        'On: left/right 90° side photo outlines smoothly shape the forehead, nose, lips, and chin via FLAME (automatic Huber camera with head-pitch compensation, or locked manually via Mark side points). Off: side photos only give texture and Compare.', 'Bandingkan: tumpuk foto samping': 'Compare: side photo overlay',
    'Bandingkan: berdampingan foto samping': 'Compare: side photo side by side',
    'Bandingkan foto samping butuh Generate dengan foto samping 90°.': 'Side photo comparison needs a Generate with a 90° side photo.', 'Bentuk wajah dari model kepala 3D FLAME (v2)': 'Face shape from the FLAME 3D head model (v2)',
    'Model kepala statistik FLAME 2023 Open (CC-BY-4.0) disesuaikan ke titik wajah semua foto (dan kedalaman AI), lalu perubahan bentuknya dipindah ke base secara rapat - bukan hanya di titik wajah. Hasilnya selalu bentuk wajah manusia yang wajar.':
        'The FLAME 2023 Open statistical head model (CC-BY-4.0) is fitted to the face points of all photos (and the AI depth), then its shape change is carried onto the base densely - not only at the face points. The result is always a plausible human face shape.', 'Kedalaman wajah dari AI (dari foto depan; v2)': 'Face depth from AI (from the front photo; v2)',
    'Foto depan tidak membawa kedalaman: mancung hidung, dahi dan dagu dari samping ikut base. Model AI kedalaman (Depth Anything V2 Small) membacanya dari foto depan, dikalibrasi pada 300 base (galat profil 20-35% lebih kecil); dipakai juga bila ada foto ¾ / samping.':
        'A front photo carries no depth: nose projection, forehead and chin from the side follow the base. The AI depth model (Depth Anything V2 Small) reads it from the front photo, calibrated on 300 bases (20-35% smaller profile error); also used when there are ¾ / side photos.', 'Mati (rambut donor)': 'Off (donor hair)', 'Tanam ulang helai (lanjutan, eksperimen)': 'Plant strands again (advanced, experimental)',
    'Cangkang mengikuti foto (cara PK)': 'Shell following the photo (PK way)', 'Arah sisiran': 'Comb direction', 'Otomatis (menjauh dari ubun-ubun)': 'Automatic (away from the crown)',
    'Generate rambut dengan AI (dari foto)': 'Generate hair with AI (from photo)',
    'AI Adaptif (3D Sculpt + Hairline)': 'AI Adaptive (3D Sculpt + Hairline)',
    'AI Generatif 3D (Sintesis Rambut Penuh)': 'AI Generative 3D (Full Hair Synthesis)',
    'Otomatis (baca dari foto)': 'Automatic (read from photo)',
    'Rambut AI (dari foto)': 'AI Hair (from photo)',
    'AI pilih otomatis (dari foto)': 'AI picks automatically (from the photo)',
    'Kualitas tinggi: bandingkan rambut teratas, rakit & bentuk ke foto (+±2 menit)':
        'High quality: compare the top hairs, assemble & shape to the photo (+~2 min)',
    'AI Hybrid 3D: 6 kandidat rambut teratas + spesialis poni & ekor dibuat semua, juga rambut rakitan '
    '(atas, samping, belakang dari kandidat yang paling cocok di sana); yang siluetnya paling mirip foto '
    'dipakai, lalu poni, volume & ekornya dibentuk ke foto (tiap langkah dicek lewat render). '
    'Hanya saat "AI pilih otomatis"; pilihan manual tetap dipakai apa adanya.':
        'AI Hybrid 3D: the top 6 hair candidates plus fringe and tail specialists are all built, and an assembled '
        'hair too (top, sides, back each from the candidate that fits there best); the one whose silhouette is '
        'closest to the photo is used, then its fringe, volume and tails are shaped to the photo (each step '
        'checked by render). Only with "AI picks automatically"; a manual pick is used as it is.',
    'Rambut kualitas tinggi': 'High quality hair',
    'AI Hybrid 3D: kandidat rambut teratas dibuat semua, juga rambut rakitan; yang siluetnya paling mirip foto dipakai, lalu poni, volume & ekornya dibentuk ke foto (+±2 menit per wajah).':
        'AI Hybrid 3D: the top hair candidates are all built, and an assembled hair too; the one whose silhouette '
        'is closest to the photo is used, then its fringe, volume and tails are shaped to the photo (+~2 min per face).',
    'Belah tengah': 'Centre parting',
    'Mode': 'Mode',
    'Centang untuk membuat rambut 3D otomatis mengikuti siluet foto (tanpa memilih model donor). Hapus centang untuk memakai model rambut donor dari library.':
        'Check to generate 3D hair automatically following the photo silhouette (without choosing a donor model). Uncheck to use a donor hair model from the library.',
    'AI Adaptif: membentuk ulang siluet 3D donor (atas, samping, poni) & garis rambut dahi mengikuti foto. AI Generatif 3D: membangun mesh rambut 3D multi-lapis penuh (cap + helai dalam + helai luar) langsung mengikuti bentuk, tekstur, dan fade foto.':
        'AI Adaptive: reshapes the donor 3D silhouette (crown, sides, fringe) & forehead hairline to match the photo. AI Generative 3D: synthesizes a full multi-layer 3D hair mesh (base cap + inner shingles + outer silhouette) directly from the photo\'s shape, texture, and fade.',
    'Arah sisiran rambut AI (otomatis membaca alur helai foto, atau pilih arah manual).':
        'AI hair comb direction (automatically reads the photo\'s strand flow, or choose manually).',
    'ALUR KERJA': 'WORKFLOW', 'SISTEM': 'SYSTEM',
    '01   Foto & Profil': '01   Photo & Profile', '02   Generate': '02   Generate',
    '03   Bentuk & Tekstur': '03   Shape & Texture', '04   Edit Tekstur': '04   Edit Texture',
    '05   Preview 3D': '05   3D Preview', '06   Pasang ke Game': '06   Install to Game',
    '07   Pengaturan': '07   Settings',
    '01 · Foto & Identitas Pemain': '01 · Photo & Player Identity',
    '02 · Generate & Pemilihan Model': '02 · Generate & Model Selection',
    '03 · Bentuk 3D & Tekstur': '03 · 3D Shape & Texture',
    '04 · Editor Tekstur UV & Tato': '04 · UV Texture & Tattoo Editor',
    '05 · Preview Akhir & Miniface': '05 · Final Preview & Miniface',
    '06 · Export & Pasang ke PES 2021': '06 · Export & Install to PES 2021',
    '07 · Pengaturan & Library': '07 · Settings & Library',
    'Simpan': 'Save', 'Export Face': 'Export Face',
    '▲ Tampilkan Log': '▲ Show Log', '▼ Sembunyikan Log': '▼ Hide Log',
    'Tema warna aksen': 'Accent colour theme', 'Tema Warna': 'Colour Theme',
    'Tampilkan Panel Log Proses': 'Show Process Log Panel',
    'Proyek Baru': 'New Project', 'Buka Proyek…': 'Open Project…', 'Simpan Proyek': 'Save Project',
    'Generate Massal (Excel / CSV)…': 'Batch Generate (Excel / CSV)…',
    'Export & Pasang ke Game': 'Export & Install to Game', 'Keluar': 'Quit',
    'Reset Bentuk 3D': 'Reset 3D Shape', 'Reset Tekstur': 'Reset Texture', 'Reset Rambut': 'Reset Hair',
    'Kelola Sumber Base…': 'Manage Base Sources…', 'Bantuan': 'Help',
    'Panduan Singkat': 'Quick Guide', 'Tentang Okarin': 'About Okarin',
    'Belum ada pemain': 'No player yet', '●  Belum ada foto': '●  No photo yet',
    'Tampilkan Menu Navigasi Kiri': 'Show Left Navigation Sidebar',
    'Sembunyikan menu navigasi kiri (Ctrl+\\)': 'Hide left navigation sidebar (Ctrl+\\)',
    'Tampilkan menu navigasi kiri (Ctrl+\\)': 'Show left navigation sidebar (Ctrl+\\)',
    'Tekstur & Jenggot': 'Texture & Beard', 'Rambut & Warna': 'Hair & Color',
    'Esensial': 'Essential', 'Semua': 'All',
    '🛡 Front Faces Only ON (180° terkunci)': '🛡 Front Faces Only ON (180° locked)',
    '🔓 Tembus 180° AKTIF (sisi berlawanan ikut bergerak)': '🔓 Through 180° ACTIVE (opposite side moves)',
    '✨ Cukur Bersih Semua (Matikan 2D & 3D)': '✨ Clean Shave All (Disable 2D & 3D)',
    'Dimatikan (klik TERAPKAN)': 'Disabled (click APPLY)',
    'Tanpa jenggot': 'No beard', 'Auto dari foto': 'Auto from photo',
    'Aktif: Jenggot': 'Active: Beard', 'Aktif: Kumis': 'Active: Moustache',
    'Aktif: Jenggot & Kumis': 'Active: Beard & Moustache',
    'Jenggot Tekstur (2D) — aktifkan di wajah': '2D Texture Beard — enable on face',
    'Kumis Tekstur (2D) — aktifkan di atas bibir': '2D Texture Moustache — enable above lip',
    'Jenggot 3D (Mesh Helai)': '3D Beard (Strand Mesh)',
    'Kumis 3D (Mesh Helai)': '3D Moustache (Strand Mesh)',
    '▸  Pengaturan Penempelan Foto (Lanjutan)': '▸  Photo Projection Settings (Advanced)',
    '▾  Pengaturan Penempelan Foto (Lanjutan)': '▾  Photo Projection Settings (Advanced)',
    'Punuk / lengkungan batang hidung': 'Nose bridge hump / curve',
    'Ujung hidung naik / turun (Tilt)': 'Nose tip tilt (up / down)',
    'Besar / bulat ujung hidung': 'Nose tip width / bulb',
    'Kemiringan mata (Canthal Tilt)': 'Eye tilt (Canthal Tilt)',
    'Kantung mata / bawah mata': 'Under-eye fullness / bags',
    'Ketajaman / kotak rahang': 'Jawline sharpness / squareness',
    'Bawah dagu (Double Chin)': 'Under-chin fullness (Double Chin)',
    'Tebal / lebar leher': 'Neck width / thickness',
    'Tinggi garis jidat / dahi': 'Forehead hairline height',
    'Ukuran telinga': 'Ear size', 'Tinggi posisi telinga': 'Ear vertical height',
    'Ukuran cuping telinga': 'Ear lobe size',
    'Panduan UV': 'UV Guides', 'Pipet warna': 'Eyedropper',
    'Geser kanvas': 'Hand / Pan', 'Zoom': 'Zoom',
    'Stamp (S)': 'Clone Stamp (S)', 'Haluskan (R)': 'Smooth (R)',
    'Kuas Warna (B)': 'Color Brush (B)', 'Pipet Warna (I)': 'Eyedropper (I)',
    'Kulit Base (E)': 'Base Skin (E)', 'Kembalikan (H)': 'Restore (H)',
    'Alt+Klik = titik sumber': 'Alt+Click = clone source',
    'Alt+Klik = pipet warna': 'Alt+Click = pick color',
    'Klik di kanvas untuk ambil warna': 'Click canvas to sample color',
    'Hapus proyeksi foto → kulit base': 'Erase photo projection → base skin',
    'Hapus goresan editan': 'Erase painted edits',
    'Sapukan untuk melembutkan': 'Brush to smooth area',
    'Disisir ke belakang': 'Combed back', 'Disisir ke depan (poni)': 'Combed forward (fringe)',
    'Belah samping kiri pemain': "Side parting, player's left", 'Belah samping kanan pemain': "Side parting, player's right",
    'Arah helai yang ditanam (bila rambut 3D dari foto dicentang).': 'Direction of the planted strands (when 3D hair from the photo is on).', 'Rambut 3D dari foto (v2, eksperimen)': '3D hair from the photo (v2, experimental)',
    'Tanam ulang helai rambut mengikuti foto': 'Plant the hair strands again to follow the photo',
    'Helai donor dipakai sebagai bahan saja: semuanya ditanam ulang di kulit kepala, di bagian yang berambut di foto, setebal siluet rambut di foto, mengarah menjauh dari ubun-ubun. Cocok untuk rambut pendek - sedang; donor dengan banyak helai memberi rambut yang lebih padat. TERAPKAN untuk melihatnya.':
        "The donor's strands are only material: all are planted again on the scalp where the photo shows hair, as thick as the photo's hair outline, pointing away from the crown. For short to medium hair; a donor with many strands gives denser hair. APPLY to see it.", 'wajah terlalu kecil / resolusi rendah': 'face too small / low resolution', 'foto buram': 'blurred photo',
    'cahaya tidak rata (satu sisi gelap)': 'uneven light (one side dark)', 'kepala tidak menghadap lurus': 'head not facing the camera',
    'Foto depan terbaik: menghadap lurus, cahaya rata, tajam, wajah besar (mis. foto profil resmi / studio).':
        'Best front photo: facing straight, even light, sharp, a large face (e.g. an official / studio portrait).', 'Generate Massal': 'Batch generate', 'Generate massal (banyak pemain)…': 'Batch generate (many players)…',
    'Banyak pemain sekaligus, satu foto depan per pemain; nama & Face ID bisa dari daftar Excel / CSV. Tiap face disimpan sebagai proyek.':
        'Many players at once, one front photo each; names & Face IDs can come from an Excel / CSV list. Each face is saved as a project.',
    'Satu foto depan per pemain. Isi Nama & ID, atau muat daftar Excel / CSV (nama + Face ID) yang dicocokkan dengan nama file foto. Tiap face dibuat otomatis (base & rambut terbaik) dan disimpan sebagai proyek: buka dengan "Buka" untuk mengedit, lalu export.':
        'One front photo per player. Type the name & ID, or load an Excel / CSV list (name + Face ID) matched to the photo file names. Each face is made automatically (best base & hair) and saved as a project: "Open" it to edit, then export.',
    'Muat Excel / CSV…': 'Load Excel / CSV…', 'Hapus baris': 'Remove rows', 'Export + pasang ke game setelah dibuat': 'Export + install to game when made',
    'Foto': 'Photo', 'Nama pemain': 'Player name', 'Face ID': 'Face ID', 'Status': 'Status', 'Menunggu': 'Waiting',
    'Batal': 'Cancel', 'Generate semua': 'Generate all', 'Daftar pemain (Excel / CSV)': 'Player list (Excel / CSV)',
    'Daftar tidak bisa dibaca:': 'The list cannot be read:',
    '{n} pemain di daftar, {m} dari {k} foto cocok (nama & ID terisi).': '{n} players in the list, {m} of {k} photos matched (name & ID filled in).',
    'Baris {r}: isi Face ID (angka) dulu.': 'Row {r}: fill in the Face ID (a number) first.',
    'Library base masih kosong. Bangun library di tab 07 dulu.': 'The base library is empty. Build it in tab 07 first.',
    'Ada Face ID yang dipakai dua kali.': 'A Face ID is used twice.', 'Isi folder cpk Sider di tab 06 dulu.': 'Fill in the Sider cpk folder in tab 06 first.',
    'Hasil yang ada di work untuk ID ini akan diganti: {ids}. Lanjutkan?': 'The results in work for these IDs will be replaced: {ids}. Continue?',
    '{ok} berhasil, {bad} gagal.': '{ok} done, {bad} failed.', 'Membuat face…': 'Building face…', 'Merender preview…': 'Rendering preview…',
    'Export + install…': 'Export + install…', 'Selesai': 'Done', 'Gagal': 'Failed', 'Buka': 'Open',
    'Generate massal masih berjalan. Hentikan?': 'Batch generate is still running. Stop it?', 'Sculpt': 'Sculpt',
    'Sculpt 3D: kepala, rambut, kumis & jenggot (seperti Blender)': 'Sculpt 3D: head, hair, moustache & beard (like Blender)',
    'Tekan / tarik (Draw; Shift = masuk)': 'Draw (push out; Shift = in)',
    'Kepala (kulit wajah, leher, kulit kepala)': 'Head (face, neck and scalp skin)',
    'Rambut + kumis & jenggot': 'Hair + moustache & beard',
    '↶  Undo': '↶  Undo', '↷  Redo': '↷  Redo', 'Reset sasaran ini': 'Reset this target', 'Reset semua sculpt': 'Reset all sculpt',
    'Mode sculpt aktif: titik biru = yang bisa digerakkan, pink = yang kena kuas (oranye = sisi simetri). Klik kiri + seret di 3D (paling kuat di tengah, memudar ke tepi; hanya lapisan terdepan). Kepala: rambut, kumis & jenggot, bulu mata dan bola mata ikut bergeser bersama kulit di bawahnya. Putar: Alt + seret atau klik tengah; geser tampilan: klik kanan; Ctrl+Z = undo, Ctrl+Y = redo. Disimpan otomatis per ID; dipakai saat TERAPKAN / EXPORT.':
        'Sculpt mode on: blue points can be moved, pink ones are under the brush (orange = mirrored side). Left-drag in 3D (strongest in the middle, fading to the edge; front layer only). Head: hair, moustache & beard, eyelashes and eyeballs move with the skin under them. Orbit: Alt + drag or the middle button; pan: right button; Ctrl+Z = undo, Ctrl+Y = redo. Saved per ID automatically; used on APPLY / EXPORT.', 'Simpan proyek': 'Save project', 'Buka proyek': 'Open project',
    'Buka proyek face': 'Open face project',
    'Buka face yang pernah disimpan (otomatis tiap export, atau lewat Simpan proyek) untuk diedit lagi.':
        'Open a saved face (saved on every export, or with Save project) to edit it again.',
    'Simpan face ini (foto, pilihan, slider, warna, editan tekstur) ke folder proyek.':
        'Save this face (photos, choices, sliders, colours, texture edits) to a project folder.',
    'Proyek disimpan:': 'Project saved:', 'Proyek dibuka:': 'Project opened:',
    'Bukan folder proyek (tidak ada proyek.json):': 'Not a project folder (no proyek.json):',
    'Hasil yang ada di work untuk ID ini akan diganti isi proyek. Lanjutkan?':
        "This ID's current results in work will be replaced by the project. Continue?",
    'Tunggu proses yang sedang berjalan selesai dulu.': 'Wait for the running process to finish first.',
    'EXPORT': 'EXPORT', 'Kembalikan backup': 'Restore backup', 'Buka folder hasil': 'Open output folder',
    'Pengaturan': 'Settings', 'Python pipeline (venv dengan MediaPipe)': 'Pipeline Python (venv with MediaPipe)',
    'Folder library (index.jsonl, hair_index.jsonl)': 'Library folder (index.jsonl, hair_index.jsonl)',
    'Sumber base (face yang dipakai sebagai dasar)': 'Base sources (faces used as a starting point)',
    'Centang folder yang dipakai. Urutan atas = prioritas bila ID sama ada di beberapa folder. Boleh folder '
    'face\\real atau folder cpk (berisi Asset\\…). Folder baru harus diindeks sekali lewat "Bangun / perbarui library".':
        'Tick the folders to use. Top = priority when the same ID exists in several folders. A face\\real folder or '
        'a cpk folder (containing Asset\\…) both work. New folders must be indexed once with "Build / update library".',
    'Bangun / perbarui library': 'Build / update library',
    'Folder sumber base (face\\real atau folder cpk)': 'Base source folder (face\\real or cpk folder)',
    'Bawaan base (tidak dipindah)': 'Base\'s own hair (no transfer)', 'Nama pemain': 'Player name',
    'Face ID / Player ID, contoh 100117': 'Face ID / Player ID, e.g. 100117',
    'ID = pemain di PES 2021 yang wajahnya akan diganti.': 'ID = the PES 2021 player whose face gets replaced.',
    'Base face': 'Base face', 'Pilih manual…': 'Choose manually…', '3D bebas': 'Free 3D',
    'Bandingkan: tumpuk foto': 'Compare: photo overlay', 'Bandingkan: berdampingan': 'Compare: side by side',
    'Tampilan': 'View', 'Foto': 'Photo', 'Ukuran': 'Size', 'Kekerasan': 'Hardness', 'Opacity': 'Opacity',
    'Undo': 'Undo', 'Redo': 'Redo', 'Menyimpan editan tekstur': 'Saving texture edits', 'Merender preview': 'Rendering preview',
    'Edit tekstur': 'Edit texture', 'Belum ada face untuk ID ini. Jalankan Generate dulu.': 'No face for this ID yet. Run Generate first.',
    'Bentuk rambut (mm / %)': 'Hair shape (mm / %)', 'Warna rambut (termasuk alis)': 'Hair color (brows included)',
    'Warna rambut 3D (helai)': 'Color: 3D hair (strands)',
    'Warna rambut cat di kulit kepala (tekstur)': 'Color: hair painted on the scalp (texture)',
    'Warna alis': 'Color: brows', 'Warna kumis & jenggot': 'Color: moustache & beard', 'Warna kumis & jenggot 3D (helai)': 'Color: 3D moustache & beard (strands)', 'Warna kumis & jenggot cat (tekstur)': 'Color: painted moustache & beard (texture)',
    'Saturasi': 'Saturation', 'Kontras': 'Contrast',
    'Belum ada.\nDibuat saat Generate.': 'None yet.\nMade by Generate.', 'Tambah folder…': 'Add folder…', 'Hapus': 'Remove',
    'Sumber base': 'Base sources',
    'Folder ditambahkan. Indeks sekarang? (bisa lama untuk ribuan face; bisa dilanjutkan bila terputus)':
        'Folder added. Index it now? (can take long for thousands of faces; resumes if interrupted)',
    'Library': 'Library', 'Centang minimal satu sumber base.': 'Tick at least one base source.',
    'Mengindeks siluet rambut': 'Indexing hair silhouettes', 'Menandai base template UV': 'Flagging template-UV bases',
    'Tambah foto': 'Add photos', 'Foto (*.jpg *.jpeg *.png *.webp)': 'Photos (*.jpg *.jpeg *.png *.webp)',
    'Belum ada foto.': 'No photos yet.', 'Tambahkan foto depan dulu (tab Foto).': 'Add a front photo first (Photo tab).',
    'Isi Face ID / Player ID dulu (tab Foto).': 'Enter the Face ID / Player ID first (Photo tab).',
    'Gagal': 'Failed', 'Selesai.': 'Done.', 'Membuat face': 'Building face',
    'Wajah tidak\nterdeteksi di foto': 'No face\nfound in the photo', 'Export': 'Export', 'Kembalikan': 'Restore',
    'Isi ID dan folder cpk Sider dulu.': 'Enter the ID and the Sider cpk folder first.',
    'Bandingkan butuh hasil Generate terbaru (kamera foto belum ada).': 'Compare needs a fresh Generate result (no photo camera yet).',
    'Render sistem (3D)': 'System render (3D)', 'Potongan foto asli (latar dihapus)': 'Cut-out of the real photo (background removed)',
    'Memilih base & rambut dari library': 'Choosing base & hair from the library', 'Install': 'Install',
    'Isi folder cpk Sider dulu.': 'Enter the Sider cpk folder first.', 'Miniface': 'Miniface',
    'Potongan foto belum ada (Generate ulang dulu), atau pilih "Render sistem".':
        'No photo cut-out yet (regenerate first), or choose "System render".',
    'Mengembalikan backup': 'Restoring backup',
    'Pilih base untuk melihat pratinjau': 'Select a base to preview it', 'Pakai': 'Use', 'Dari folder…': 'From folder…',
    'Batal': 'Cancel', 'Folder face (berisi #Win\\face.fpk)': 'Face folder (containing #Win\\face.fpk)', 'Folder': 'Folder',
    'Folder ini tidak berisi #Win\\face.fpk.': 'This folder has no #Win\\face.fpk.',
    'Stamp / clone': 'Stamp / clone', 'Haluskan': 'Smooth', 'Kuas warna': 'Color brush', 'Kulit base (hapus foto)': 'Base skin (remove photo)',
    'Kembalikan (hapus editan)': 'Restore (remove edits)', 'Belum ada tekstur. Jalankan Generate dulu.': 'No texture yet. Run Generate first.',
    'Bahasa / Language': 'Bahasa / Language',
    'Membaca foto': 'Reading photos', 'depan': 'front', '¾ kiri': '¾ left', '¾ kanan': '¾ right',
    'samping kiri': 'side left', 'samping kanan': 'side right', 'belakang (diabaikan)': 'back (ignored)',
    'Library base masih kosong. Buka tab 07 PENGATURAN, tambahkan folder face (mis. livecpk\\faces), lalu klik '
    '"Bangun / perbarui library".':
        'The base library is empty. Open tab 07 SETTINGS, add a face folder (e.g. livecpk\\faces), then click '
        '"Build / update library".',
    'Bahasa diganti. Mulai ulang aplikasi sekarang?': 'Language changed. Restart the app now?',
    # face shape sliders (shape.py)
    'Dahi': 'Forehead', 'Lebar dahi': 'Forehead width', 'Dahi maju/mundur': 'Forehead forward/back', 'Alis': 'Brows',
    'Tinggi alis': 'Brow height', 'Alis maju/mundur (tulang alis)': 'Brow ridge forward/back',
    'Ujung luar alis naik/turun': 'Outer brow up/down', 'Mata': 'Eyes', 'Jarak mata': 'Eye spacing', 'Tinggi mata': 'Eye height',
    'Mata maju/mundur': 'Eyes forward/back', 'Besar mata': 'Eye size', 'Bukaan mata (kelopak)': 'Eye opening (lids)',
    'Sudut luar mata naik/turun': 'Outer eye corner up/down', 'Hidung': 'Nose', 'Lebar cuping hidung': 'Nostril width',
    'Lebar batang hidung': 'Nose bridge width', 'Mancung hidung': 'Nose projection', 'Pangkal hidung maju/mundur': 'Nose root forward/back',
    'Ujung hidung maju/mundur': 'Nose tip forward/back', 'Panjang hidung (ujung turun)': 'Nose length (tip down)', 'Pipi': 'Cheeks',
    'Lebar tulang pipi': 'Cheekbone width', 'Tulang pipi naik/turun': 'Cheekbones up/down', 'Tulang pipi maju': 'Cheekbones forward',
    'Pipi tembam (ke samping)': 'Full cheeks (sideways)', 'Pipi tebal ke depan': 'Full cheeks (forward)', 'Pipi naik/turun': 'Cheeks up/down',
    'Mulut': 'Mouth', 'Lebar mulut': 'Mouth width', 'Posisi mulut naik/turun': 'Mouth up/down', 'Mulut maju/mundur': 'Mouth forward/back',
    'Sudut bibir naik/turun': 'Mouth corners up/down', 'Tebal bibir atas': 'Upper lip thickness', 'Tebal bibir bawah': 'Lower lip thickness',
    'Rahang & dagu': 'Jaw & chin', 'Lebar wajah': 'Face width', 'Lebar rahang': 'Jaw width', 'Sudut rahang naik/turun': 'Jaw angle up/down',
    'Rahang maju/mundur': 'Jaw forward/back', 'Lebar dagu': 'Chin width', 'Panjang dagu': 'Chin length', 'Dagu maju/mundur': 'Chin forward/back',
    'Seluruh dagu maju/mundur': 'Whole chin forward/back', 'Seluruh dagu naik/turun': 'Whole chin up/down',
    'Kepala & telinga': 'Head & ears', 'Tinggi kepala atas': 'Upper head height', 'Lebar kepala atas': 'Upper head width',
    'Telinga keluar/masuk': 'Ears out/in', 'Leher': 'Neck', 'Besar / kecil leher': 'Neck bigger / smaller',
    'Kumis & jenggot 3D (diterapkan saat TERAPKAN)': '3D moustache & beard (applied on APPLY)',
    'Pakai kumis 3D dari donor rambut / base': "Keep the hair donor's / base's 3D moustache",
    'Pakai jenggot 3D dari donor rambut / base': "Keep the hair donor's / base's 3D beard",
    'Ujung dalam alis naik/turun': 'Inner brow up/down', 'Lengkung (puncak) alis': 'Brow arch (peak)',
    'Jarak antar alis': 'Distance between brows', 'Kelopak atas naik/turun': 'Upper eyelid up/down',
    'Kelopak bawah naik/turun': 'Lower eyelid up/down', 'Sudut dalam mata naik/turun': 'Inner eye corner up/down',
    'Sudut dalam mata ke luar/tengah': 'Inner eye corner out/in', 'Sudut luar mata melebar': 'Outer eye corner wider',
    'Cuping hidung naik/turun': 'Nostrils up/down', 'Cekungan bawah tulang pipi': 'Hollow under the cheekbones',
    'Bibir atas naik/turun': 'Upper lip up/down', 'Bibir bawah naik/turun': 'Lower lip up/down',
    'Bibir atas maju/mundur': 'Upper lip forward/back', 'Bibir bawah maju/mundur': 'Lower lip forward/back',
    "Puncak bibir atas (cupid's bow)": "Upper lip peaks (cupid's bow)",
    'Garis pertemuan bibir naik/turun': 'Lip line up/down', 'Lebar sudut rahang': 'Jaw angle width',
    'Garis rahang bawah naik/turun': 'Lower jaw line up/down', 'Tinggi dahi': 'Forehead height',
    'Dahi atas maju/mundur (kemiringan)': 'Upper forehead forward/back (slope)',
    # hair shape sliders (hairshape.py)
    'Panjang rambut': 'Hair length', 'Volume / tebal': 'Volume / thickness', 'Jambul (tinggi atas)': 'Quiff (top height)',
    'Poni maju/mundur': 'Fringe forward/back', 'Lebar samping': 'Side width', 'Ukuran keseluruhan (%)': 'Overall size (%)',
    'Panjang poni (turun)': 'Fringe length (down)', 'Panjang belakang': 'Back length', 'Panjang samping / cambang': 'Side / sideburn length',
    'Belahan / condong kiri-kanan': 'Parting / lean left-right', 'Sisir ke depan / belakang': 'Comb forward / back',
    'Belakang menonjol': 'Back fullness', 'Berantakan / acak': 'Messy / random',
    'Samping maju/mundur': 'Sides forward/back', 'Geser kiri / kanan': 'Shift left / right', 'Geser naik / turun': 'Shift up / down', 'Geser maju / mundur': 'Shift forward / back',
    # v1.0.0 Design 1 Editor Overhaul (Tabs 01-05, Sculpt Rail, Beard Card, Hair Swatches, Photoshop Tab 04)
    '★  Belum ada foto utama': '★  No main photo yet',
    '+ Tambah Foto…': '+ Add Photo…',
    '★ Jadikan Utama': '★ Set as Main',
    '📍 Titik Samping 90°…': '📍 Mark 90° Side Points…',
    'SUDUT FOTO DIUNGGAH': 'UPLOADED PHOTO ANGLES',
    'Utama (★ depan) · Tambahan: ¾ (±30–60°) & samping 90° kiri/kanan': 'Main (★ front) · Extra: ¾ (±30–60°) & 90° left/right side',
    '📂 Buka Proyek…': '📂 Open Project…',
    '💾 Simpan Proyek': '💾 Save Project',
    'IDENTITAS PEMAIN': 'PLAYER IDENTITY',
    'Face ID = ID pemain di PES 2021 yang wajahnya akan diganti.': 'Face ID = PES 2021 player ID whose face will be replaced.',
    'ENGINE PEMBACAAN BENTUK 3D': '3D SHAPE RECONSTRUCTION ENGINE',
    'Lanjut ke Generate  →': 'Continue to Generate  →',
    '⚡  BUAT FACE OTOMATIS': '⚡  AUTO GENERATE FACE',
    'Satu klik: memilih base & rambut paling mirip, membentuk mesh 3D FLAME, memproyeksikan foto, memproses jenggot & bola mata, lalu merender preview.':
        'One click: selects closest base & hair, fits 3D FLAME mesh, projects photo, processes beard & eyeballs, and renders preview.',
    'Generate Ulang Pilihan': 'Regenerate Choice',
    'Next Base ›': 'Next Base ›',
    '📦 Generate Massal…': '📦 Batch Generate…',
    'Manual…': 'Manual…',
    'BASE FACE & JENGGOT 3D': 'BASE FACE & 3D BEARD',
    'Jenggot 3D': '3D Beard',
    'Kumis & jenggot 3D diambil dari base ini. On / off dan warnanya bisa diatur di Tab 03 → Tekstur & Jenggot.':
        '3D moustache & beard are taken from this base. Toggle ON/OFF and recolor in Tab 03 → Texture.',
    'MODE RAMBUT & FILTER': 'HAIR MODE & FILTERS',
    'Donor Library': 'Donor Library',
    'AI Adaptif': 'AI Adaptive',
    'AI Hybrid 3D ★': 'AI Hybrid 3D ★',
    'Pakai model rambut donor langsung dari library sesuai kandidat.': 'Use donor hair model directly from library candidate.',
    'Bentuk ulang siluet rambut donor & garis dahi mengikuti foto.': 'Reshape donor hair silhouette & forehead hairline to match photo.',
    'Pilih topologi Konami terbaik (12.186 varian), lepas headband, sculpt 3D & warna sinkron.':
        'Picks best Konami topology (12,186 variants), strips headbands, 3D sculpts & locks hair color.',
    'Arah sisiran AI:': 'AI comb direction:',
    'Arah sisiran rambut AI (otomatis membaca alur helai foto, atau pilih arah manual).':
        'AI hair comb direction (auto-read from photo strands or pick manually).',
    'Donor rambut': 'Hair donor',
    'Panjang': 'Length',
    'BASE FACE TERPILIH': 'SELECTED BASE FACE',
    'RAMBUT TERPILIH': 'SELECTED HAIR',
    'KUMIS & JENGGOT 3D': '3D MOUSTACHE & BEARD',
    'KANDIDAT RAMBUT CEPAT (KLIK UNTUK GANTI INSTAN)': 'QUICK HAIR CANDIDATES (CLICK TO SWAP INSTANTLY)',
    'Kamera:': 'Camera:',
    'Depan': 'Front',
    'Reset Sculpt': 'Reset Sculpt',
    'Reset sculpt pada sasaran yang aktif (Shift+klik: reset semua sculpt)':
        'Reset sculpt on active target (Shift+click: reset all sculpt)',
    'Kepala (Kulit)': 'Head (Skin)',
    'Rambut 3D': '3D Hair',
    'Rambut + Jenggot': 'Hair + Beard',
    'Mode Orbit Kamera (Putar & Lihat 3D)': 'Camera Orbit Mode (Rotate & Inspect 3D)',
    'Sculpt Grab — Geser / Tarik Mesh': 'Sculpt Grab — Move / Pull Mesh',
    'Sculpt Draw — Timbul / Cekung (Shift = masuk)': 'Sculpt Draw — Raise / Push In (Shift = invert)',
    'Sculpt Inflate — Kembungkan / Kempiskan (Shift)': 'Sculpt Inflate — Expand / Shrink (Shift = invert)',
    'Sculpt Smooth — Haluskan Permukaan': 'Sculpt Smooth — Smooth Surface',
    'Front Faces Only (AKTIF): Mengunci titik di sisi berlawanan 180° agar tidak ikut tergeser.\nKlik untuk mematikan jika ingin menggeser sisi depan & belakang (180°) sekaligus.':
        'Front Faces Only (ON): Locks opposite-side (180°) vertices so they never move accidentally.\nClick to disable if you want to push through both front & back.',
    'Tampilkan Jaring Mesh (Wireframe ala Blender)': 'Show Mesh Wireframe Overlay (Blender-style)',
    'Simetri Kiri-Kanan (Mirror X)': 'Left-Right Symmetry (Mirror X)',
    'Tampilkan Titik Vertex saat Sculpt': 'Show Vertex Dots while Sculpting',
    'Undo Sculpt (Ctrl+Z)': 'Undo Sculpt (Ctrl+Z)',
    'Redo Sculpt (Ctrl+Y)': 'Redo Sculpt (Ctrl+Y)',
    '🛡 Front Faces Only ON (180° terkunci)': '🛡 Front Faces Only ON (180° locked)',
    '🔓 Tembus 180° AKTIF (sisi berlawanan ikut bergerak)': '🔓 180° Through-Sculpt ON (back side moves too)',
    'Putar: seret (Sculpt: Alt+seret/tengah) · Geser: klik kanan · Zoom: roda · [ ] = radius · 2× klik = depan':
        'Orbit: drag (Sculpt: Alt+drag/middle) · Pan: right-drag · Zoom: wheel · [ ] = radius · 2× click = front',
    'Cari slider (mis. hidung, telinga, rahang)…': 'Search sliders (e.g. nose, ear, jaw)…',
    'Esensial': 'Essential',
    'Semua': 'All',
    'Esensial: slider inti paling sering dipakai. Klik untuk tampilkan semua slider detail.':
        'Essential: core anatomical sliders. Click to show all detailed sliders.',
    'Reset Bentuk': 'Reset Shape',
    'Reset Tekstur': 'Reset Texture',
    '🧔  KUMIS & JENGGOT (ON / OFF)': '🧔  MOUSTACHE & BEARD (ON / OFF)',
    'Auto dari foto': 'Auto from photo',
    'Jenggot 2D (Tekstur wajah)': '2D Beard (Face texture)',
    'Kumis 2D (Tekstur atas bibir)': '2D Moustache (Upper lip texture)',
    'Jenggot 3D (Mesh helai)': '3D Beard (Strand mesh)',
    'Kumis 3D (Mesh helai)': '3D Moustache (Strand mesh)',
    'Menyalakan / mematikan jenggot tekstur (2D) secara independen. Klik TERAPKAN untuk menerapkan.':
        'Toggle 2D painted beard independently. Click APPLY to rebuild.',
    'Menyalakan / mematikan kumis tekstur (2D) terpisah dari jenggot.':
        'Toggle 2D painted moustache independently from beard.',
    'Menyalakan / mematikan helai jenggot 3D (termasuk yang terpasang otomatis saat Generate).':
        'Toggle 3D beard strands independently (including auto-grafted ones).',
    'Menyalakan / mematikan helai kumis 3D secara terpisah.':
        'Toggle 3D moustache strands independently.',
    'Ketebalan': 'Thickness',
    'Preset jenggot library otomatis': 'Auto library beard preset',
    '✨ Cukur Bersih Semua (2D & 3D)': '✨ Clean Shave All (2D & 3D)',
    'Mematikan seluruh kumis & jenggot (2D maupun 3D). Klik TERAPKAN untuk menyimpan.':
        'Turn off all moustache & beard (both 2D & 3D). Click APPLY to save.',
    'Dimatikan (klik TERAPKAN)': 'Turned off (click APPLY)',
    'Aktif:': 'Active:',
    'Jenggot': 'Beard',
    'Kumis': 'Moustache',
    'Tanpa jenggot': 'No beard',
    'Warna kulit (Live)': 'Skin color (Live)',
    'Tutup mulut terbuka & netralkan senyum di foto': 'Close open mouth & neutralize smile in photo',
    'Paksa jenggot tekstur (walau foto tidak berjenggot)': 'Force 2D painted beard (even if photo has none)',
    '▸  Pengaturan Penempelan Foto (Lanjutan)': '▸  Photo Projection Settings (Advanced)',
    '▾  Pengaturan Penempelan Foto (Lanjutan)': '▾  Photo Projection Settings (Advanced)',
    'Kedalaman wajah dari AI (Depth Anything V2)': 'AI Face Depth (Depth Anything V2)',
    'Membaca kedalaman hidung, dahi & dagu langsung dari foto depan.':
        'Estimates nose, brow & chin depth directly from the front photo.',
    'Model kepala 3D FLAME 2023 (anatomi rapat)': 'FLAME 2023 3D Head Model (dense anatomy)',
    'Menyesuaikan bentuk kepala 3D FLAME ke semua foto yang diunggah.':
        'Fits the 3D FLAME head model to all uploaded photos.',
    'Solver profil foto samping 90° (Huber)': '90° Side Profile Solver (Huber)',
    'Bentuk telinga dari foto depan': 'Ear Shape from the Front Photo',
    'Garis luar telinga di foto depan membentuk daun telinga. Kedua telinga harus terlihat dan wajah menghadap '
    'depan; kalau tidak, telinga base dipakai. Cek di 3D: anting besar bisa terbaca sebagai cuping.':
        'The ears take the shape of their outlines in the front photo. Both ears must show and the face must look '
        'straight ahead, or the base\'s ears are kept. Check the 3D view: a large earring can be read as the lobe.',
    'Hidup: garis profil foto samping 90° ikut membentuk dahi, hidung, bibir, dan dagu secara halus.':
        'On: 90° side profile outline smoothly shapes forehead, nose, lips, and chin.',
    'WARNA CEPAT RAMBUT 3D': 'QUICK 3D HAIR COLOR',
    '✔ Warna sinkron': '✔ Synced Color',
    '✔ Warna kustom aktif': '✔ Custom Dye Active',
    '🎨 Warna kustom (klik TERAPKAN)': '🎨 Custom Dye (click APPLY)',
    'Hitam Pekat': 'Jet Black', 'Coklat Tua': 'Dark Brown', 'Coklat': 'Brown',
    'Pirang': 'Blonde', 'Merah / Auburn': 'Red / Auburn', 'Abu / Silver': 'Grey / Silver',
    'Bentuk rambut (ringkas, mm / %)': 'Hair shape (curated, mm / %)',
    'Bentuk kumis & jenggot 3D (mm)': '3D moustache & beard shape (mm)',
    'Reset Bentuk & Warna Rambut': 'Reset Hair Shape & Color',
    '📂 Muat Tato…': '📂 Load Tattoo…',
    'Preset Janggut (G):': 'Beard Preset (G):',
    '✨ Tanpa Jenggot (Kulit Bersih)': '✨ Clean Shave (Bare Skin)',
    'Navigasi Kanvas': 'Canvas Navigation',
    'Geser: seret kanvas · Zoom: klik untuk perbesar, Alt+klik perkecil · Roda mouse = zoom':
        'Pan: drag canvas · Zoom: click to zoom in, Alt+click to zoom out · Mouse wheel = zoom',
    'Stamp / Clone (S) — Alt+Klik titik sumber lalu sapukan': 'Clone Stamp (S) — Alt+Click source then paint',
    'Haluskan / Smooth (R)': 'Smooth Brush (R)',
    'Kuas Warna (B) — Alt+Klik = Pipet': 'Color Brush (B) — Alt+Click = Eyedropper',
    'Pipet Warna / Eyedropper (I)': 'Eyedropper (I)',
    'Kulit Base / Hapus Foto (E)': 'Base Skin / Erase Photo (E)',
    'Kembalikan Asli / Hapus Editan (H)': 'Restore Original / Erase Edits (H)',
    'Tempel Gambar / Tato (T)': 'Stamp Image / Tattoo (T)',
    'Preset Janggut Library (G)': 'Library Beard Presets (G)',
    'Geser Kanvas (Space)': 'Hand / Pan Canvas (Space)',
    'Zoom Kanvas (Z)': 'Zoom Canvas (Z)',
    'Warna kuas aktif (klik untuk pilih warna)': 'Active brush color (click to pick)',
    'LAYER EDITAN & INFO': 'EDIT LAYER & INFO',
    'Hapus Semua Editan': 'Clear All Edits',
    'Rambut: satu titik tekstur dipakai banyak helai sekaligus. Bila kumis/jenggot 3D dipakai, separuh kanan atlas adalah salinan kumis & jenggot.':
        'Hair: each texture spot is shared by many strands. When 3D moustache/beard is active, the right half of the atlas is the beard copy.',
    'Pintasan Photoshop: S = Stamp (Alt+klik sumber) · R = Haluskan · B = Kuas · I = Pipet · E = Kulit Base · H = Kembalikan · T = Tato · G = Janggut · [ ] = Ukuran · Ctrl+Z/Y = Undo/Redo.':
        'Photoshop shortcuts: S = Stamp (Alt+click source) · R = Smooth · B = Brush · I = Eyedropper · E = Base Skin · H = Restore · T = Tattoo · G = Beard · [ ] = Brush Size · Ctrl+Z/Y = Undo/Redo.',
    'TEMPEL TATO / GAMBAR (T)': 'STAMP TATTOO / IMAGE (T)',
    '1. Klik "Muat Tato…" di bar atas (PNG transparan atau latar polos — latar dibuang otomatis).\n2. Atur ukuran W/H, rotasi, dan Opacity.\n3. Klik langsung pada model 3D di atas atau di tekstur 2D untuk menempelkan tato.':
        '1. Click "Load Tattoo…" in the top bar (transparent PNG or plain background — auto-removed).\n2. Adjust W/H size, rotation, and Opacity.\n3. Click directly on the 3D model above or on the 2D UV texture to place.',
    'Opacity tato': 'Tattoo opacity',
    'Galeri Preset Janggut Library': 'Library Beard Presets Gallery',
    'Klik jenggot dari library untuk pasang instan (live di 3D). Atur Ketebalan di bar atas; Ctrl+Z batal.':
        'Click any beard from the library to apply instantly (live in 3D). Adjust Thickness above; Ctrl+Z to undo.',
    'TURNAROUND KEPALA (DEPAN · ¾ · SAMPING 90°)': 'HEAD TURNAROUND (FRONT · ¾ · 90° SIDE)',
    '✔ Warna sinkron dengan Tab 03': '✔ Color synced with Tab 03',
    'LENGAN & PAHA (SKIN MATCH & TATO)': 'ARMS & THIGHS (SKIN MATCH & TATTOOS)',
    'MINIFACE (MENU GAME)': 'MINIFACE (IN-GAME MENU)',
    '🚀  EXPORT & PASANG KE GAME  →': '🚀  EXPORT & INSTALL TO GAME  →',
    'Sembunyikan / tampilkan menu navigasi kiri (Ctrl+\\)': 'Hide / show left navigation sidebar (Ctrl+\\)',
    'Sembunyikan menu navigasi kiri (Ctrl+\\)': 'Hide left navigation sidebar (Ctrl+\\)',
    'Tampilkan menu navigasi kiri (Ctrl+\\)': 'Show left navigation sidebar (Ctrl+\\)',
    'Tampilkan Menu Navigasi Kiri': 'Show Left Navigation Sidebar',
    'Tampilkan Panel Log Proses': 'Show Process Log Panel',
    '▲ Tampilkan Log': '▲ Show Log',
    '▼ Sembunyikan Log': '▼ Hide Log',
    'Simpan': 'Save',
    'Simpan proyek face saat ini (Ctrl+S)': 'Save current face project (Ctrl+S)',
    'Buka halaman Export & Pasang ke Game': 'Open Export & Install to Game page',
    'Tema Warna': 'Color Theme',
    'Tema warna aksen': 'Accent color theme',
    'ALUR KERJA': 'WORKFLOW',
    'SISTEM': 'SYSTEM',
    'Belum ada pemain': 'No player yet',
    '●  Belum ada foto': '●  No photo yet',
    'Telinga': 'Ears',
    'Warna': 'Color',
    'Kumis & Jenggot 3D': '3D Moustache & Beard',
    'Warna mata / iris': 'Eye / iris color',
    'Kekuatan iris (%)': 'Iris strength (%)',
    'Bola mata sendiri (warna iris penuh)': 'Own eyeballs (full iris color)',
    'Ukuran mata': 'Eye size',
    'Panjang hidung': 'Nose length',
    'Ujung hidung naik/turun (Tilt)': 'Nose tip up/down (Tilt)',
    'Ketebalan bibir atas': 'Upper lip thickness',
    'Ketebalan bibir bawah': 'Lower lip thickness',
    'Telinga melebar / rapat': 'Ear flare / tuck',
    'Otomatis: 5 kandidat terbaik dari library. Manual: cari ID di seluruh library atau folder face mana pun.':
        'Automatic: top 5 library candidates. Manual: search any ID across the library or pick any face folder.',
    'Fade samping': 'Side fade',
    'Mati (tanpa fade)': 'Off (no fade)',
    'Low Taper Fade': 'Low Taper Fade',
    'Mid Taper Fade': 'Mid Taper Fade',
    'High Taper Fade': 'High Taper Fade',
    'Atur tingkat potongan taper fade di sisi kiri/kanan & tengkuk (AI Hybrid 3D). Klik TERAPKAN untuk menerapkan.':
        'Adjust side & nape taper fade intensity (AI Hybrid 3D). Click APPLY to rebuild.',
    '🔍 Cari ID dari Player.bin…': '🔍 Lookup ID from Player.bin…',
    'Opsional: cari & isi otomatis Nama + Face ID dari file Player.bin patch Anda (atur path Player.bin di Tab 07 Pengaturan, atau tetap isi manual di atas).':
        'Optional: search & auto-fill Name + Face ID from your patch Player.bin (configure path in Tab 07 Settings, or keep typing manually above).',
    'Isi manual Nama & Face ID, atau pilih otomatis dari Player.bin patch (Tab 07).':
        'Enter Name & Face ID manually, or pick automatically from your patch Player.bin (Tab 07).',
    'Database pemain PES (Player.bin — opsional, sesuai patch)': 'PES player database (Player.bin — optional, per patch)',
    'Kosong = isi Face ID manual di Tab 01 (atau pilih Player.bin patch Anda)':
        'Empty = manual Face ID entry in Tab 01 (or select your patch Player.bin)',
    'Bersihkan': 'Clear',
    'Kosongkan Player.bin (kembali ke input Face ID manual saja).': 'Clear Player.bin (revert to manual Face ID entry only).',
    'Kosong = isi Nama & Face ID secara manual di Tab 01.': 'Empty = enter Name & Face ID manually in Tab 01.',
    'File Player.bin tidak ditemukan — cek kembali path di atas.': 'Player.bin file not found — check the path above.',
    'File Player.bin tidak ditemukan:': 'Player.bin file not found:',
    'Player.bin tidak bisa dibaca:': 'Could not read Player.bin:',
    'Pilih file Player.bin / daftar pemain': 'Choose Player.bin / player list',
    'Pilih Player.bin': 'Select Player.bin',
    'File Player.bin belum diatur di Tab 07 Pengaturan.\nMau pilih file Player.bin patch Anda sekarang?':
        'No Player.bin file is set in Tab 07 Settings yet.\nWould you like to select your patch Player.bin now?',
    'Cari Player ID dari Player.bin': 'Lookup Player ID from Player.bin',
    'Ketik nama pemain, nama punggung, atau Face ID…': 'Type player name, shirt name, or Face ID…',
    '{n} pemain': '{n} players',
    '{n} pemain siap dicari dari Player.bin (bisa ganti kapan saja sesuai patch).':
        '{n} players ready to search from Player.bin (switch anytime per patch).',
    'Ganti file…': 'Change file…',
    'Nama punggung': 'Shirt name',
    'Pilih Pemain': 'Select Player',
    'Pemain dipilih dari Player.bin:': 'Player selected from Player.bin:',
    'ID otomatis dari Player.bin:': 'Auto ID from Player.bin:',
    'Daftar pemain (Player.bin / Excel / CSV)': 'Player list (Player.bin / Excel / CSV)',
    # Tabler Crisp Thin SVG icon overhaul (clean icon-paired labels without emoji prefixes)
    'Belum ada foto utama': 'No main photo yet',
    'Tambah Foto…': 'Add Photo…',
    'Jadikan Utama': 'Set as Main',
    'Titik Samping 90°…': 'Mark 90° Side Points…',
    'Buka Proyek…': 'Open Project…',
    'Simpan Proyek': 'Save Project',
    'Cari ID dari Player.bin…': 'Lookup ID from Player.bin…',
    'Lanjut ke Generate': 'Continue to Generate',
    'BUAT FACE OTOMATIS': 'AUTO GENERATE FACE',
    'Generate Massal…': 'Batch Generate…',
    'Front Faces Only ON (180° terkunci)': 'Front Faces Only ON (180° locked)',
    'Tembus 180° AKTIF (sisi berlawanan ikut bergerak)': '180° Through-Sculpt ON (back side moves too)',
    'KUMIS & JENGGOT (ON / OFF)': 'MOUSTACHE & BEARD (ON / OFF)',
    'Cukur Bersih Semua (2D & 3D)': 'Clean Shave All (2D & 3D)',
    'Pengaturan Penempelan Foto (Lanjutan)': 'Photo Projection Settings (Advanced)',
    'Warna sinkron': 'Synced Color',
    'Warna kustom aktif': 'Custom Dye Active',
    'Warna kustom (klik TERAPKAN)': 'Custom Dye (click APPLY)',
    'Muat Tato…': 'Load Tattoo…',
    'Tanpa Jenggot (Kulit Bersih)': 'Clean Shave (Bare Skin)',
    'Warna sinkron dengan Tab 03': 'Color synced with Tab 03',
    'EXPORT & PASANG KE GAME': 'EXPORT & INSTALL TO GAME',
    'Tampilkan Log': 'Show Log',
    'Sembunyikan Log': 'Hide Log',
    'Naikkan prioritas': 'Move priority up',
    'Turunkan prioritas': 'Move priority down',
    'Undo': 'Undo',
    'Redo': 'Redo',
    'List': 'List',
    'Grid': 'Grid',
    # Batch Generate Pro (multi-angle 2-4 views, contact sheet auto-split, Player.bin, AI Hair Hybrid 3D, Export/Miniface)
    'Kelola Sudut Foto': 'Manage Photo Angles',
    'Tambahkan 1 foto depan, 2–4 foto multi-sudut (depan + samping 90° kiri/kanan + belakang 180°), atau 1 lembar contact sheet 2×2. Sudut depan & samping akan dideteksi otomatis saat Generate.':
        'Add 1 front photo, 2–4 multi-angle photos (front + 90° left/right sides + 180° back), or 1 2×2 contact sheet. Angles are detected automatically during Generate.',
    'Hapus Foto': 'Remove Photo',
    'Simpan Sudut': 'Save Angles',
    '{n} foto terpasang': '{n} photos attached',
    'Tambah foto sudut': 'Add angle photos',
    'Minimal harus ada 1 foto untuk setiap pemain.': 'At least 1 photo is required per player.',
    'Tarik & lepas foto (1 foto depan, lembar 2×2 4-sisi) atau folder pemain (berisi 2–4 sudut per pemain). Isi Nama & ID secara manual, atau cocokkan otomatis dari Player.bin / Excel / CSV. Setiap face tersimpan sebagai proyek lengkap (proyek\\) dan siap dibuka kembali di Tab 01–05.':
        'Drag & drop photos (single front photo or 2×2 4-side sheet) or player folders (2–4 angles per player). Type Name & ID manually or auto-match from Player.bin / Excel / CSV. Every face is saved as a complete project (proyek\\) ready to reopen in Tabs 01–05.',
    'Tambah 1 foto depan atau lembar 2×2 per pemain (bisa pilih banyak file sekaligus).':
        'Add 1 front photo or 2×2 sheet per player (multiple files supported).',
    'Tambah Folder Pemain…': 'Add Player Folders…',
    'Pilih folder berisi subfolder per pemain (tiap subfolder berisi 1–4 foto sudut), atau pilih 1 folder pemain yang berisi beberapa sudut foto.':
        'Pick a squad folder containing one subfolder per player (1–4 angle photos each), or pick a single player folder with multiple angle photos.',
    'Cocokkan ID…': 'Match IDs…',
    'Cocokkan Nama & Face ID otomatis dari Player.bin (Tab 07) atau file Excel / CSV / TXT.':
        'Auto-match Names & Face IDs from Player.bin (Tab 07) or an Excel / CSV / TXT list.',
    'Cocokkan dari Player.bin (Tab 07)': 'Match from Player.bin (Tab 07)',
    'Muat file lain (Player.bin / Excel / CSV)…': 'Load another file (Player.bin / Excel / CSV)…',
    'Hapus Baris': 'Remove Rows',
    'Mode rambut:': 'Hair mode:',
    'Fade samping:': 'Side fade:',
    'Jenggot 3D otomatis': 'Auto 3D beard',
    'Jika foto berjenggot/berkumis, otomatis pilih & pasang helai jenggot 3D terbaik (sama seperti Tab 02).':
        'When the photo has facial hair, automatically pick & graft the closest 3D beard strands (same as Tab 02).',
    'AI Depth + FLAME + Profil 90°': 'AI Depth + FLAME + 90° Profile',
    'Aktifkan seluruh mesin bentuk 3D (Depth Anything V2, FLAME 2023, dan solver profil 90° Huber).':
        'Enable the full 3D shape reconstruction suite (Depth Anything V2, FLAME 2023, and 90° Huber side solver).',
    'Bola mata sendiri': 'Own eyeballs',
    'Setelah selesai:': 'After finish:',
    'Simpan Proyek saja (proyek\\)': 'Save Project only (proyek\\)',
    'Simpan Proyek + Export ZIP (HASIL\\)': 'Save Project + Export ZIP (HASIL\\)',
    'Simpan Proyek + Export & Install ke Game (Sider)': 'Save Project + Export & Install to Game (Sider)',
    'Miniface:': 'Miniface:',
    'Potongan foto asli': 'Original photo crop',
    'Lewati baris yang sudah Selesai': 'Skip already Finished rows',
    'Saat klik Generate lagi, baris berstatus Selesai tidak diulang (cocok untuk melanjutkan antrean).':
        'When running Generate again, already-Finished rows are skipped (ideal for resuming a queue).',
    'Foto / Folder': 'Photo / Folder',
    'Sudut': 'Angles',
    'Siap': 'Ready',
    'Hentikan': 'Stop',
    'GENERATE SEMUA': 'GENERATE ALL',
    'Klik untuk menambah / menghapus sudut foto pemain ini (depan, ¾, 90° kiri/kanan, 180° belakang).':
        'Click to add or remove photo angles for this player (front, ¾, 90° left/right, 180° back).',
    'Cari & pilih Face ID pemain ini dari Player.bin': 'Search & pick this player\'s Face ID from Player.bin',
    '1 foto': '1 photo',
    '{n} sudut': '{n} angles',
    '{n} sudut ★': '{n} angles ★',
    '{n} pemain di antrean.': '{n} players in queue.',
    '{n} pemain di antrean ({a} ditambahkan dari folder).': '{n} players in queue ({a} added from folder).',
    'Pilih folder pemain (atau folder berisi subfolder per pemain)': 'Select player folder (or squad folder with player subfolders)',
    'Tambah Folder Pemain': 'Add Player Folders',
    'Tidak ada foto baru yang ditemukan di folder tersebut.': 'No new photos found in that folder.',
    'Tambahkan foto atau folder pemain ke tabel dulu sebelum mencocokkan ID.': 'Add photos or player folders to the table first before matching IDs.',
    '{n} pemain di daftar, {m} dari {k} baris cocok (nama & ID terisi).': '{n} players in list, {m} of {k} rows matched (name & ID filled).',
    'Semua baris sudah berstatus Selesai. Hapus centang "Lewati baris yang sudah Selesai" untuk mengulang.':
        'All rows are already Finished. Uncheck "Skip already Finished rows" to re-run them.',
    'Dihentikan': 'Stopped',
    'Membaca sudut foto': 'Reading photo angles',
    'Membaca sudut foto…': 'Reading photo angles…',
    'Export ZIP': 'Export ZIP',
    'Export ZIP…': 'Export ZIP…',
    # Batch Live 3D QC Inspector, Pop-out 3D, Round-Trip Studio Edit & Selective QC Export
    'Kembali ke Batch': 'Back to Batch',
    'Kembali ke jendela Generate Massal (perubahan yang disimpan otomatis tersinkron)':
        'Return to Batch Generate window (saved edits are auto-synced)',
    'Tarik & lepas foto (1 foto depan, lembar 2×2 4-sisi) atau folder pemain (berisi 2–4 sudut per pemain). Setelah selesai, klik baris (↑ / ↓) untuk inspeksi 3D di kanan, tekan Spasi untuk Lulus QC, atau klik Edit 3D / Edit Tekstur.':
        'Drag & drop photos (1 front photo or 2×2 4-side sheet) or player folders (2–4 angles each). Once done, click any row (↑ / ↓) to inspect 3D on the right, press Space to Approve QC, or jump to Edit 3D / Edit Texture.',
    'Inspeksi 3D': '3D Inspection',
    'Putar: seret kiri · Geser: klik kanan · Zoom: roda mouse · 2× klik = reset':
        'Orbit: left-drag · Pan: right-drag · Zoom: mouse wheel · 2× click = reset',
    'Lulus QC': 'Approve QC',
    '✔ Lulus QC': '✔ Approved',
    '✎ Diedit': '✎ Edited',
    '✔ Ter-export': '✔ Exported',
    '✔ Terpasang': '✔ Installed',
    'Edit 3D': 'Edit 3D',
    'Edit Tekstur': 'Edit Texture',
    'Edit 3D (Tab 03)': 'Edit 3D (Tab 03)',
    'Edit Tekstur (Tab 04)': 'Edit Texture (Tab 04)',
    'Tutup': 'Close',
    'INSPEKSI 3D & QC': '3D & QC INSPECTOR',
    'Belum dipilih': 'None selected',
    'Perbesar 3D': 'Pop-out 3D',
    'Buka jendela pop-up 3D ukuran besar untuk memutar & membandingkan wajah lebih leluasa.':
        'Open a large pop-out 3D window to rotate and compare the face comfortably.',
    'Pilih baris berstatus Selesai untuk memutar hasil 3D secara langsung di sini.\n\n• Seret kiri = putar 360° · Roda = zoom · Klik kanan = geser\n• Panah ↑ / ↓ = pindah pemain cepat\n• Spasi = tandai Lulus QC':
        'Select any Done row to inspect & orbit the 3D result live here.\n\n• Left-drag = 360° orbit · Wheel = zoom · Right-drag = pan\n• Up / Down arrows = jump between players\n• Space = toggle Approve QC',
    '3D Live': 'Live 3D',
    'Turnaround & Miniface': 'Turnaround & Miniface',
    'Turnaround · Miniface': 'Turnaround · Miniface',
    'Engine 3D AI': 'AI 3D Engine',
    'Mata sendiri': 'Own eyeballs',
    'Wajah membawa bola mata sendiri (warna iris penuh).': 'Face includes own custom eyeballs (full iris color).',
    'Lewati Selesai': 'Skip Done',
    'Belum ada preview turnaround.': 'No turnaround preview yet.',
    'Belum ada preview. Jalankan Generate dulu.': 'No preview yet. Run Generate first.',
    'Miniface 3D': '3D Miniface',
    'Miniface Foto': 'Photo Miniface',
    'Tandai pemain ini Lulus QC & siap untuk Export massal (pintasan: Spasi di tabel).':
        'Mark this player as Approved QC & ready for batch export (shortcut: Space in table).',
    'Ulang Baris': 'Re-run Row',
    'Generate ulang khusus baris pemain ini saja (mengikuti sudut & pengaturan saat ini).':
        'Re-generate only this player row (using its current angles & batch settings).',
    'Buka langsung di Tab 03 Bentuk & Tekstur (sculpt, slider, rambut, jenggot). Simpan/TERAPKAN otomatis tersinkron ke Batch.':
        'Open directly in Tab 03 3D Shape & Texture (sculpt, sliders, hair, beard). APPLY / Save auto-syncs back to Batch.',
    'Buka langsung di Tab 04 Editor Tekstur UV & Tato (Clone Stamp, Smooth, Tato, Janggut). SIMPAN EDITAN otomatis tersinkron ke Batch.':
        'Open directly in Tab 04 Texture Studio (Clone Stamp, Smooth, Tattoo, Beard). SAVE EDITS auto-syncs back to Batch.',
    'Export Lulus QC (0)': 'Export Approved (0)',
    'Export Lulus QC ({n})': 'Export Approved ({n})',
    'Export Selesai ({n})': 'Export Done ({n})',
    'Export / Install massal semua pemain yang sudah ditandai Lulus QC (atau semua yang Selesai).':
        'Batch export / install all Approved QC players (or all Done players).',
    'Export ZIP ke HASIL\\': 'Export ZIP to HASIL\\',
    'Export & Install ke Game (Sider)': 'Export & Install to Game (Sider)',
    'Export Massal': 'Batch Export',
    'Belum ada baris ditandai Lulus QC. Export semua {n} pemain yang berstatus Selesai?':
        'No rows are marked Approved QC yet. Export all {n} Done players?',
    'Folder proyek belum tersedia untuk baris ini.': 'Project folder is not available for this row yet.',
    'Buka proyek ini di jendela utama (Tab 03 Bentuk & Tekstur)': 'Open this project in the main window (Tab 03 Shape & Texture)',
    # Gelombang 1: Persistent Worker Parallel, 3D Beard Candidate Strip & Fox Engine Stadium Lighting Presets
    'Paralel:': 'Parallel:',
    '1 worker': '1 worker',
    '2 worker ★': '2 workers ★',
    '1 worker: hemat RAM (model AI tetap hangat di RAM). 2 worker ★: proses 2 pemain sekaligus (~2× lebih cepat, butuh RAM ≥ 8 GB).':
        '1 worker: low RAM (AI models stay warm in RAM). 2 workers ★: process 2 players at once (~2× faster, needs ≥ 8 GB RAM).',
    'KANDIDAT JENGGOT 3D CEPAT (KLIK UNTUK GANTI)': 'QUICK 3D BEARD CANDIDATES (CLICK TO SWAP)',
    'Kandidat jenggot & kumis 3D terbaik: klik untuk langsung memasangnya ke wajah.':
        'Top ranked 3D beard & moustache candidates: click to apply immediately.',
    'Bawaan': 'Default',
    'Pakai kumis & jenggot bawaan donor rambut (tanpa donor jenggot 3D terpisah).':
        'Use the hair donor\'s default facial hair (no separate 3D beard donor).',
    'kecocokan': 'match',
    'Pratinjau pencahayaan Fox Engine PES 2021 (Studio, Stadion Siang, Stadion Malam).':
        'PES 2021 Fox Engine lighting preview (Studio, Day Stadium, Night Floodlights).',
    'Studio': 'Studio',
    'Siang': 'Day',
    'Malam': 'Night',
    'Stadion Siang': 'Day Stadium',
    'Stadion Malam': 'Night Stadium',
    # Gelombang 2: Before/After Split, Unified Undo, Blender OBJ Bridge, Multi-Layer Tab 04, Multi-Sudut v2, Two-Tone Ombre & Hair Controls
    'B/A': 'B/A',
    'Belah layar Sebelum / Sesudah (seret garis tengah di viewport 3D untuk membandingkan editan live vs hasil awal).':
        'Before / After split-screen wipe (drag the center divider in the 3D viewport to compare live edits vs baseline).',
    'Belah layar Sebelum / Sesudah AKTIF — seret garis tengah ke kiri/kanan di viewport 3D.':
        'Before / After split-screen ON — drag the center divider left/right in the 3D viewport.',
    'Belah layar Sebelum / Sesudah dimatikan.': 'Before / After split-screen turned off.',
    'Blender': 'Blender',
    'Blender Bridge: Export mesh wajah & rambut ke .obj (dengan tekstur) atau Import hasil sculpt .obj dari Blender.':
        'Blender Bridge: Export face & hair meshes to .obj (with textures) or Import a sculpted .obj from Blender.',
    'Export .obj ke Blender…': 'Export .obj to Blender…',
    'Import .obj dari Blender…': 'Import .obj from Blender…',
    'Export .obj ke Blender': 'Export .obj to Blender',
    'Import .obj dari Blender': 'Import .obj from Blender',
    'Import .obj gagal': 'OBJ Import Failed',
    'Export .obj ke Blender selesai.': 'OBJ exported for Blender.',
    'OBJ diekspor ({m} mesh, {v} vertex, {t} tekstur):': 'OBJ exported ({m} meshes, {v} vertices, {t} textures):',
    'Tips Blender: aktifkan "Keep Vertex Order" saat Import & Export OBJ agar bisa diimpor balik ke Okarin.':
        'Blender tip: enable "Keep Vertex Order" on Import & Export OBJ so it can be re-imported into Okarin.',
    'Import .obj selesai: {m} mesh diperbarui ({v} vertex, maks {mm} mm).':
        'OBJ imported: {m} meshes updated ({v} vertices, max {mm} mm).',
    'Undo Bentuk / Warna / Sculpt (Ctrl+Z)': 'Undo Shape / Color / Sculpt (Ctrl+Z)',
    'Redo Bentuk / Warna / Sculpt (Ctrl+Y)': 'Redo Shape / Color / Sculpt (Ctrl+Y)',
    'Undo Tab 03 diterapkan.': 'Tab 03 Undo applied.',
    'Redo Tab 03 diterapkan.': 'Tab 03 Redo applied.',
    'LAYER EDITAN': 'EDIT LAYERS',
    '+ Layer': '+ Layer',
    'Tambah layer kosong baru di atas layer aktif (non-destruktif)': 'Add a new empty layer above the active layer (non-destructive)',
    'Duplikat layer aktif': 'Duplicate active layer',
    'Naikkan urutan layer': 'Move layer up',
    'Turunkan urutan layer': 'Move layer down',
    'Hapus layer aktif': 'Delete active layer',
    'Opacity layer': 'Layer opacity',
    'Hapus semua goresan di seluruh layer tekstur ini': 'Clear all strokes across every layer of this texture',
    'Klik untuk memilih layer aktif · Centang = tampil/sembunyi · 2× klik = ganti nama.':
        'Click to select active layer · Check = show/hide · Double-click = rename.',
    'Ganti nama layer': 'Rename layer',
    'Nama layer:': 'Layer name:',
    'Pintasan: S = Stamp (Alt+klik) · R = Haluskan · B = Kuas · I = Pipet · E = Base · H = Asli · T = Tato · G = Janggut · [ ] = Ukuran · Ctrl+Z/Y.':
        'Shortcuts: S = Stamp (Alt+click) · R = Smooth · B = Brush · I = Eyedropper · E = Base · H = Restore · T = Tattoo · G = Beard · [ ] = Size · Ctrl+Z/Y.',
    'Ikuti siluet rambut foto samping/belakang (gondrong/mullet)':
        'Follow side/back photo hair silhouette (long/mullet)',
    'Opsional (MATI bawaan): aktifkan khusus jika Anda mengunggah foto samping 90° / belakang 180° dan ingin siluet rambut 3D panjang / mullet / ponytail ikut dibentuk mengikuti foto samping & belakang.':
        'Optional (OFF by default): enable specifically when uploading 90° side / 180° back photos for long/mullet/ponytail 3D hair sculpting.',
    'Rambut 90°/180°': '90°/180° Hair',
    'Opsional (MATI bawaan): aktifkan khusus rambut gondrong/mullet/ponytail yang punya foto samping/belakang.':
        'Optional (OFF by default): enable specifically for long/mullet/ponytail hair with side/back photos.',
    'Warna 2-Tone / Ombre (Akar → Ujung)': 'Two-Tone / Ombre Color (Root → Tip)',
    'Pilih warna ujung rambut (Ombre)': 'Pick hair tip color (Ombre)',
    'Warna ujung': 'Tip color',
    'Kuat ombre': 'Ombre strength',
    'Batas akar/ujung': 'Root/tip split',
    'Buka telinga': 'Clear ears',
    'Tengkuk belakang': 'Rear nape drop',
    'Kerapatan poni': 'Fringe tightness',
    # Final i18n audit fixes (0 untranslated leaks!)
    'SEBELUM': 'BEFORE',
    'SESUDAH': 'AFTER',
    'ID {pid} · {n} foto': 'ID {pid} · {n} photos',
    'ID — · 0 foto': 'ID — · 0 photos',
    'AI Hybrid 3D (Option B · Penuh)': 'AI Hybrid 3D (Option B · Full)',
    '🧩  Rakit Manual 2-Bagian…': '🧩  Manual 2-Part Hair Assembly…',
    'Rakit Manual 2-Bagian': 'Manual 2-Part Hair Assembly',
    'Gabungkan 2 donor rambut secara manual pada face yang sudah dibuat: pilih donor Atas/Poni (Cap) dan donor Samping/Belakang (mode Two-Block/Fade atau Mullet).':
        'Manually combine 2 hair donors on the current face: pick a Top/Fringe (Cap) donor and a Sides/Back donor (Two-Block/Fade or Mullet mode).',
    'Pilih 2 donor rambut berbeda dari library untuk digabungkan ke face saat ini (warna diselaraskan otomatis ke donor Atas/Poni).':
        'Choose 2 different library hair donors to assemble onto the current face (colour is matched automatically to the Top/Fringe donor).',
    'Atas / Poni (Cap)': 'Top / Fringe (Cap)',
    'Samping / Belakang': 'Sides / Back',
    'Pola sambungan': 'Seam pattern',
    'Two-Block / Fade (atas penuh + samping & tengkuk)': 'Two-Block / Fade (full top + clean sides & nape)',
    'Mullet / Panjang (poni atas + samping & ekor)': 'Mullet / Long (top fringe + sides & back tails)',
    'Belum dipilih': 'Not selected',
    'Pilih…': 'Choose…',
    '⚡  Rakit & Pasang': '⚡  Assemble & Apply',
    'Pilih donor Atas / Poni (Cap)': 'Choose Top / Fringe (Cap) donor',
    'Pilih donor Samping / Belakang': 'Choose Sides / Back donor',
    'Merakit rambut manual': 'Assembling hair manually',
    'Buat face terlebih dahulu (BUAT FACE OTOMATIS) sebelum memakai Rakit Manual 2-Bagian.':
        'Generate the face first (CREATE FACE AUTOMATICALLY) before using Manual 2-Part Hair Assembly.',
    'Donor Atas/Poni dan Samping/Belakang sama — pilih dua donor berbeda untuk merakit.':
        'Top/Fringe and Sides/Back donors are identical — pick two different donors to assemble.',
    'Proyek baru siap. Tambahkan foto depan.': 'New project ready. Add a front photo.',
    'Model kaki di preview & untuk tempel tato; di game mengikuti Panjang Kaus Kaki.':
        'Leg model in preview & for placing tattoos; in-game it follows Sock Length.',
    'Terkunci: lebar & tinggi proporsional': 'Locked: proportional width & height',
    'Wajah/leher, lengan, paha: tato depan diulang ke sisi belakang.':
        'Face/neck, arms, thighs: front tattoo wraps onto the back side.',
    'Lingkar penuh': 'Full wrap',
    'Keras': 'Hardness',
    'Alt+Klik = sumber': 'Alt+Click = source',
    'Bila foto berjenggot / berkumis, jenggot tekstur Konami dari library yang bentuknya paling mirip dipasang.':
        'When the photo has facial hair, the closest Konami beard texture from the library is applied.',
    'Wajah membawa bola mata sendiri seperti face patch: seluruh iris memakai warna di atas (mata menatap lurus, tidak melirik). Tanpa ini game memakai bola matanya sendiri dan hanya pinggiran iris yang ikut warna; tengahnya dari data pemain (Edit).':
        'Face includes its own eyeballs like a face patch: the full iris uses the color above (eyes look straight ahead). Without this, the game uses its own eyeballs and only the outer iris ring is tinted.',
    'Bola mata digambar game dari tekstur mata; tidak tampil di 3D. Cek hasil akhir di game.':
        'Eyeballs are rendered by the game from the eye texture; not shown in 3D preview. Check final look in-game.',
    'Kemiringan dahi atas': 'Upper forehead slope',
    'Tulang alis maju/mundur': 'Brow ridge forward/back',
    'Kemiringan alis (luar/dalam)': 'Eyebrow tilt (outer/inner)',
    'Lengkungan (puncak) alis': 'Eyebrow arch height',
    'Jarak antar mata': 'Eye spacing',
    'Tinggi posisi mata': 'Eye vertical height',
    'Kedalaman mata (cekung/maju)': 'Eye depth (recessed/forward)',
    'Bukaan kelopak mata': 'Eyelid opening',
    'Sudut bibir / senyum': 'Mouth corners / smile',
    'Bibir atas maju/mundur (Overbite)': 'Upper lip protrusion (Overbite)',
    "Puncak bibir atas (Cupid's Bow)": "Upper lip peak (Cupid's Bow)",
    'Tekan / tarik (Draw)': 'Push / pull (Draw)',
    'Kembungkan (Inflate)': 'Inflate',
    'Foto (*.jpg *.jpeg *.png *.webp *.bmp)': 'Photos (*.jpg *.jpeg *.png *.webp *.bmp)',
    'Daftar (*.bin *.xlsx *.csv *.txt)': 'Lists (*.bin *.xlsx *.csv *.txt)',
    'PES Player.bin (*.bin);;Daftar pemain (*.bin *.csv *.xlsx *.txt);;Semua (*.*)':
        'PES Player.bin (*.bin);;Player list (*.bin *.csv *.xlsx *.txt);;All (*.*)',
    'Export (face tidak ditemukan)': 'Export (face not found)',
    'belakang (180°)': 'back (180°)',
    'Membaca warna & tampilan rambut donor': 'Reading donor hair colors & appearance',
    'File OBJ kosong (tidak ada vertex `v`).': 'Empty OBJ file (no `v` vertices found).',
    'Jumlah vertex tidak cocok pada: ': 'Vertex count mismatch on: ',
    '.\nDi Blender, pastikan opsi "Keep Vertex Order" aktif saat Import & Export OBJ dan jangan menambah/menghapus vertex.':
        '.\nIn Blender, make sure "Keep Vertex Order" is enabled on OBJ Import & Export and do not add/delete vertices.',
    'Tidak ada grup mesh PES (`face_high__m0`, `hair_high__m0`, ...) yang cocok di file OBJ ini.\nGunakan file .obj hasil Export dari Okarin (jangan ubah nama objek di Blender).':
        'No matching PES mesh groups (`face_high__m0`, `hair_high__m0`, ...) in this OBJ.\nUse an .obj exported by Okarin (do not rename objects in Blender).',
    'Kualitas tinggi (Dual: Non-Rakit & Rakit — bisa pilih hasil terbaik)':
        'High quality (Dual: Non-Assembled & Assembled — pick the best result)',
    'AI Hybrid 3D Dual-Mode: membangun versi Non-Rakit sekaligus versi Rakit (membandingkan kandidat teratas, rakitan 2/3-bagian & bentuk ke foto), lalu menyimpan keduanya agar Anda bisa membandingkan dan memilih hasil yang paling cocok di Tab 05 Preview atau Tab 03 3D. Hanya saat "AI pilih otomatis".':
        'AI Hybrid 3D Dual-Mode: builds both Non-Assembled and Assembled versions (comparing top candidates, 2/3-part assembly & shaping to the photo), and saves both so you can compare and pick whichever fits best in Tab 05 Preview or Tab 03 3D. Active only with "AI auto-pick".',
    'PILIH VERSI RAMBUT (AI HYBRID 3D)': 'CHOOSE HAIR VERSION (AI HYBRID 3D)',
    'Klik untuk mengganti instan di 3D, Editor & Export': 'Click to switch instantly in 3D, Editor & Export',
    'VERSI RAMBUT (NON-RAKIT vs RAKIT)': 'HAIR VERSION (NON-ASSEMBLED vs ASSEMBLED)',
    'Non-Rakit (Cepat)': 'Non-Assembled (Fast)',
    'Rakit (AI Hybrid)': 'Assembled (AI Hybrid)',
    'Non-Rakit': 'Non-Assembled',
    'Rakit (AI)': 'Assembled (AI)',
    'Gabungan': 'Combined',
    'Donor': 'Donor',
    'skor': 'score',
    'Aktif': 'Active',
    'Versi rambut aktif:': 'Active hair version:',
    'Model tidak bisa diambil:': 'Could not fetch models:',
    'Pastikan memilih folder game atau folder Data (mis. eFootball PES 2021\\Data). Bila data game terenkripsi, preview perkiraan tetap dipakai.':
        'Make sure you select the game folder or its Data folder (e.g. eFootball PES 2021\\Data). If the game data is encrypted, the approximate preview is still used.',
    # Sports Tape / Hand Bandage & Kinesio Tape + Bundled library/skin status
    'Tape / Perban (aksesoris)': 'Tape / Bandage (accessories)',
    'Tape / Perban (A)': 'Tape / Bandage (A)',
    'Lengan / Tangan': 'Arm / Hand',
    'Paha / Lutut': 'Thigh / Knee',
    'Pasang ke Layer': 'Apply to Layer',
    'Aksesoris Sports Tape / Perban Tangan & Kaki (A)': 'Sports Tape / Hand Bandage & Knee Kinesio Accessories (A)',
    'Aksesoris Tape / Perban (A)': 'Tape / Bandage Accessories (A)',
    'Pasang sports tape / perban tangan & kinesio tape kaki pada layer terpisah':
        'Apply sports hand bandages & knee/thigh kinesio tape on a separate layer',
    'Pintasan: S = Stamp (Alt+klik) · R = Haluskan · B = Kuas · I = Pipet · E = Base · H = Asli · T = Tato · G = Janggut · A = Tape · [ ] = Ukuran · Ctrl+Z/Y.':
        'Shortcuts: S = Stamp (Alt+click) · R = Smooth · B = Brush · I = Eyedropper · E = Base · H = Restore · T = Tattoo · G = Beard · A = Tape · [ ] = Size · Ctrl+Z/Y.',
    'AKSESORIS TAPE / PERBAN (A)': 'SPORTS TAPE / BANDAGE (A)',
    'Sisi': 'Side',
    'Model': 'Style',
    'Kanan pemain': "Player's right",
    'Kiri pemain': "Player's left",
    'Keduanya': 'Both',
    'Wrist Tape (Pergelangan)': 'Wrist Tape',
    'Hand & Thumb Wrap (Benzema)': 'Hand & Thumb Wrap (Benzema)',
    'Full Palm / Boxer Wrap': 'Full Palm / Boxer Wrap',
    'Finger Tape (Perban Jari)': 'Finger Tape',
    'Knee X-Wrap (Kinesio Lutut)': 'Knee X-Wrap (Kinesio)',
    'Thigh Y-Strip (Kinesio Paha)': 'Thigh Y-Strip (Kinesio)',
    'Dual Vertical Strip (2 Pita)': 'Dual Vertical Strip (2 Strips)',
    'Jempol': 'Thumb',
    'Telunjuk': 'Index',
    'Tengah': 'Middle',
    'Manis': 'Ring',
    'Kelingking': 'Pinky',
    'Jumlah lilitan': 'Ring count',
    '1 Ring (standar)': '1 Ring (standard)',
    '2 Ring (perban ganda)': '2 Rings (double band)',
    'Putih': 'White',
    'Krem': 'Cream',
    'Kuning': 'Yellow',
    'Merah': 'Red',
    'Pink': 'Pink',
    'Custom…': 'Custom…',
    'Pilih warna tape bebas (RGB)': 'Pick any custom tape color (RGB)',
    'Pasang / Perbarui Tape': 'Apply / Update Tape',
    '+ Layer Baru': '+ New Layer',
    'Tambah sebagai layer tape baru agar bisa menggabungkan beberapa tape (mis. pergelangan + jari)':
        'Add as a new tape layer so you can combine multiple wraps (e.g. wrist + finger tape)',
    'Hapus': 'Remove',
    'Hapus layer tape yang sedang aktif': 'Remove the active tape layer',
    'Dipasang pada layer terpisah (non-destruktif, aman bersama tato). Atur Opacity atau sembunyikan di panel Layer; Ctrl+Z batal.':
        'Placed on its own non-destructive layer (safe alongside tattoos). Adjust Opacity or toggle visibility in the Layers panel; Ctrl+Z undoes.',
    'Tekstur lengan / paha belum tersedia. Jalankan Generate dulu.':
        'Arm / thigh textures are not ready yet. Run Generate first.',
    'Pilih tekstur Lengan atau Paha dulu (jalankan Generate jika belum ada).':
        'Select the Arm or Thigh texture first (run Generate if not created yet).',
    'Memasang aksesoris tape 3D…': 'Applying 3D tape accessory…',
    'Model 3D lengan / paha belum tersedia (cek library\\skin atau Tab 07).':
        '3D arm / thigh models are unavailable (check library\\skin or Tab 07).',
    'Tape dipasang:': 'Tape applied:',
    'Klik SIMPAN EDITAN untuk menerapkan ke file face.': 'Click SAVE EDITS to bake into the face files.',
    'Layer tape dihapus.': 'Tape layer removed.',
    'Belum ada layer tape di tekstur ini.': 'No tape layer on this texture yet.',
    'Lengan (arm_bsm) - tato & tape tangan': 'Arm (arm_bsm) - arm tattoos & hand tape',
    'Paha (thigh_bsm) - tato & kinesio (perlu Thighmod)': 'Thigh (thigh_bsm) - leg tattoos & kinesio (needs Thighmod)',
    'Catatan kaki: tekstur kaki per pemain (thigh_bsm) tampil di game yang terpasang Thighmod / Leg Tattoo Mod; tape lengan & tangan (arm_bsm) langsung tampil di semua game.':
        'Leg note: per-player leg textures (thigh_bsm) appear only in games with Thighmod / Leg Tattoo Mod installed; arm & hand tape (arm_bsm) works in all games.',
    'Model 3D lengan / paha aktif. Seret = putar, roda = zoom, T = tempel tato, A = pasang sports tape / kinesio.':
        '3D arm / thigh models active. Drag = orbit, wheel = zoom, T = place tattoo, A = apply sports / kinesio tape.',
    'Folder game atau Data-nya (opsional — ganti model 3D lengan & paha dari patch Sider)':
        'Game or Data folder (optional — override 3D arm & thigh models from Sider patch)',
    'Opsional: model 3D & template kulit bersih sudah aktif otomatis dari library\\skin. Gunakan tombol ini hanya bila ingin memakai model custom dari patch Sider (sider.ini / Data CPK).':
        'Optional: 3D models & clean skin templates are already active automatically from library\\skin. Only use this button to override with custom Sider patch models (sider.ini / Data CPK).',
    'Library kulit bawaan aktif': 'Bundled skin library active',
    'Model 3D memakai override patch Sider': '3D models using Sider patch override',
    'Library kulit & model 3D lengan/paha aktif otomatis dari': 'Bundled skin & 3D arm/thigh models active automatically from',
    'Folder game & tombol Ambil bersifat opsional.': 'Game folder & Fetch button are optional.',
    'Model 3D lengan & paha aktif': '3D arm & thigh models active',
    'Library kulit bawaan belum ditemukan — isi folder game lalu klik Ambil, atau tambahkan folder library\\skin.':
        'Bundled skin library not found — set the game folder and click Fetch, or add library\\skin.',
    # Manual & Auto Hair Mirror (Kiri <-> Kanan)
    'Arah rambut': 'Hair direction',
    'Otomatis (ikut foto)': 'Auto (follow photo)',
    'Asli donor (tanpa mirror)': 'Original donor (no mirror)',
    'Mirror (kiri ↔ kanan)': 'Mirrored (left ↔ right)',
    'Arah belahan / sisiran rambut: Otomatis mengikuti foto, atau paksa Asli / Mirror kiri ↔ kanan. Klik "↔ Balik" untuk langsung membalik rambut model saat ini.':
        'Hair parting / comb direction: Auto follows the photo, or force Original / Mirrored left ↔ right. Click "↔ Flip" to flip the current model hair right away.',
    '↔ Balik': '↔ Flip',
    'Langsung balik arah belahan / sisiran rambut kiri ↔ kanan pada model saat ini':
        'Instantly flip hair parting / sweep direction left ↔ right on the current model',
    '↔ Mirror Rambut': '↔ Mirror Hair',
    'Balik arah belahan / sisiran rambut kiri ↔ kanan pada hasil saat ini':
        'Flip hair parting / sweep direction left ↔ right on the current result',
    'Membalik arah rambut (Mirror)': 'Mirroring hair direction',
    'Mirror Rambut': 'Mirror Hair',
    'Buat face terlebih dahulu (BUAT FACE OTOMATIS) sebelum membalik arah rambut.':
        'Generate the face first (CREATE FACE AUTOMATICALLY) before mirroring the hair.',
    # Facial Aging / Wrinkles (Tab 03 Tekstur)
    'Penuaan / keriput (%)': 'Aging / wrinkles (%)',
    'Tambahkan keriput & penuaan kulit anatomis (dahi, sudut mata, kantung mata, lipatan senyum & normal map 3D) meski foto asli masih muda/mulus. Live di 3D; klik TERAPKAN untuk menyimpan.':
        'Add anatomical facial wrinkles & mature skin aging (forehead, crow\'s feet, under-eye bags, smile lines & 3D normal map) even on smooth young photos. Live in 3D; click APPLY to save.',
    # Storage & Workspace Manager (Proyek / Work / Hasil)
    'Manajemen Penyimpanan (Hasil / Work / Proyek)…': 'Storage Manager (Exports / Work / Projects)…',
    'Manajemen Penyimpanan (Proyek / Work / Hasil)…': 'Storage Manager (Projects / Work / Exports)…',
    'Manajemen Penyimpanan (Proyek / Work / Hasil)': 'Storage Manager (Projects / Work / Exports)',
    'Manajemen Penyimpanan': 'Storage Manager',
    'Kelola Hasil / Work / Proyek…': 'Manage Exports / Work / Projects…',
    'Lihat ukuran disk & hapus file lama di Proyek, Work, atau Hasil Export agar penyimpanan tidak penuh.':
        'Inspect disk usage & delete old Projects, Work caches, or Exports to free up disk space.',
    'Cek penggunaan ruang disk folder proyek\\, work\\, dan HASIL\\; bersihkan cache sementara atau hapus proyek/export lama.':
        'Inspect disk usage of proyek\\, work\\, and HASIL\\; clean temporary caches or delete old projects/exports.',
    'Total Penggunaan Disk': 'Total Disk Usage',
    'Proyek': 'Projects',
    'Work': 'Work',
    'Hasil Export': 'Exports',
    'Muat Ulang': 'Refresh',
    'Cari nama pemain, ID, atau file…': 'Search player name, ID, or file…',
    'Buka Folder': 'Open Folder',
    'Nama / ID': 'Name / ID',
    'Keterangan': 'Details',
    'Terakhir Diubah': 'Last Modified',
    'Pilih Semua': 'Select All',
    'Batal Pilih': 'Deselect All',
    'Tampilkan di Explorer': 'Show in Explorer',
    'Muat Proyek': 'Load Project',
    'Bersihkan Cache & Temp': 'Clean Cache & Temp',
    'Menghapus sisa temp (hq_hair_*, debug_*, work/photos, prehair_*.pkl) tanpa menghapus proyek tersimpan.':
        'Removes temporary leftovers (hq_hair_*, debug_*, work/photos, prehair_*.pkl) without touching saved projects.',
    'Hapus Terpilih': 'Delete Selected',
    'Tips: menghapus file di Work tidak menghapus Proyek tersimpan maupun Hasil Export.':
        'Tip: deleting files in Work never deletes your saved Projects or Exported results.',
    'Folder proyek': 'Project folder',
    'foto': 'photos',
    'Proyek (proyek.json rusak)': 'Project (corrupt proyek.json)',
    'Sisa simpan sementara (.tmp)': 'Incomplete temp save (.tmp)',
    'file/folder': 'files/folders',
    'Cache & File Sementara (temp/debug/photos)': 'Temporary Cache & Files (temp/debug/photos)',
    'item sementara (aman dihapus)': 'temporary items (safe to delete)',
    'Folder lain': 'Other folder',
    'File lain': 'Other file',
    'Folder Export (CPK)': 'Export Folder (CPK)',
    'Arsip ZIP': 'ZIP Archive',
    'File': 'File',
    'ditolak (di luar folder aman)': 'rejected (outside safe folder)',
    'Pilih proyek valid yang ingin dibuka dulu.': 'Please select a valid project to open first.',
    'lainnya': 'more',
    'Perhatian: salah satu item adalah ID pemain yang sedang aktif di editor.':
        'Warning: one of the selected items belongs to the player currently open in the editor.',
    'Hapus permanen': 'Permanently delete',
    'item terpilih': 'selected item(s)',
    'Konfirmasi Hapus': 'Confirm Deletion',
    'Sebagian gagal dihapus': 'Some items failed to delete',
    'Berhasil dihapus': 'Deleted',
    'Berhasil menghapus': 'Successfully deleted',
    'Ruang bebas': 'Space freed',
    'Folder Work sudah bersih — tidak ada file cache sementara.':
        'Work folder is already clean — no temporary cache files found.',
    'file/folder cache sementara di Work': 'temporary cache file(s)/folder(s) in Work',
    'Proyek tersimpan di proyek\\ dan Hasil Export di HASIL\\ tidak tersentuh.':
        'Saved projects in proyek\\ and exported faces in HASIL\\ will not be touched.',
    'Cache dibersihkan:': 'Cache cleaned:',
    'item': 'items',
    # Tab 07 GPU Acceleration (DirectML / CPU)
    'Akselerasi AI (GPU / CPU)': 'AI Acceleration (GPU / CPU)',
    'Otomatis (GPU DirectML jika tersedia — direkomendasikan)': 'Automatic (DirectML GPU if available — recommended)',
    'CPU saja (kompatibilitas maksimal)': 'CPU only (maximum compatibility)',
    'Mempercepat model AI ONNX (Depth Anything V2, PES-HairNet, dll.) di GPU NVIDIA/AMD/Intel lewat DirectML. Otomatis mundur ke CPU bila GPU atau DirectML tidak tersedia.':
        'Accelerates ONNX AI models (Depth Anything V2, PES-HairNet, etc.) on NVIDIA/AMD/Intel GPUs via DirectML. Automatically falls back to CPU if GPU or DirectML is unavailable.',
    'GPU terdeteksi': 'Detected GPU',
    'Mode CPU aktif (GPU dimatikan manual).': 'CPU mode active (GPU manually disabled).',
    'Akselerasi GPU DirectML aktif': 'DirectML GPU acceleration active',
    'otomatis fallback ke CPU bila perlu.': 'automatic CPU fallback if needed.',
    'DirectML siap dipakai (otomatis fallback ke CPU bila perlu).': 'DirectML ready (automatic CPU fallback if needed).',
    'DirectML belum terpasang di worker — berjalan di CPU.': 'DirectML not installed in worker — running on CPU.',
}

# dynamic strings: (pattern on the Indonesian text, English template; {n} = translated group n)
PATTERNS = [
    (r'(.+): (.+)\. Klik "Generate ulang dengan pilihan ini"\.', '{1}: {2}. Click "Regenerate with this choice".'),
    (r'Tidak ada folder face \(<ID>\\#Win\\face\.fpk\) di\n(.+)', 'No face folders (<ID>\\#Win\\face.fpk) in\n{1}'),
    (r'Mengindeks base: (.+)', 'Indexing bases: {1}'),
    (r'(\d+) foto · utama: (.+)', '{1} photos · main: {2}'),
    (r'(.+) gagal \(lihat log\)\.', '{1} failed (see log).'),
    (r'(.+) gagal\. Detail ada di log bawah\.', '{1} failed. Details are in the log below.'),
    (r'#(\d+)  base (\S+)  ·  bentuk (\S+)  ·  kulit (\S+)', '#{1}  base {2}  ·  shape {3}  ·  skin {4}'),
    (r'#(\d+)  rambut (\S+)  ·  siluet (\S+)  ·  warna (\S+)', '#{1}  hair {2}  ·  silhouette {3}  ·  color {4}'),
    (r'Kembalikan face & miniface asli untuk ID (.+)\?', 'Restore the original face & miniface for ID {1}?'),
    (r'(.+)    \((\d+) base terindeks\)', '{1}    ({2} bases indexed)'),
    (r'(.+)    \(belum diindeks\)', '{1}    (not indexed yet)'),
    (r'(depan|¾ kiri|¾ kanan|samping kiri|samping kanan|belakang \(diabaikan\)) · (.+)', '{1} · {2}'),
    (r'★ utama · (.+)', '★ main · {1}'),
    (r'tambahan · (.+)', 'extra · {1}'),
    (r'cari ID… \((\d+) tersedia\)', 'search ID… ({1} available)'),
    (r'(\S+)\nPratinjau gagal \(tekstur tidak terbaca\)', '{1}\nPreview failed (unreadable texture)'),
    (r'(\S+)\nMerender pratinjau…', '{1}\nRendering preview…'),
    (r'── (.+)', '── {1}'),
    (r'(.+)…', '{1}…'),
    (r'Okarin Face Generator (\S+) — foto ke face PES 2021', 'Okarin Face Generator {1} — photo to PES 2021 face'),
    (r'(.+) \+ install', '{1} + install'),
    (r'Rambut: (.+)', 'Hair: {1}'),
    (r'Menyimpan editan tekstur rambut (.+)', 'Saving hair texture edits {1}'),
    (r'Menyimpan tato (.+)', 'Saving tattoos {1}'),
    (r'([\d,\.]+) pemain siap dicari dari Player\.bin \(bisa ganti kapan saja sesuai patch\)\.', '{1} players ready to search from Player.bin (switch anytime per patch).'),
    (r'([\d,\.]+) pemain', '{1} players'),
]
_PATTERNS = [(re.compile(p, re.S), t) for p, t in PATTERNS]


def T(s):
    """English for an Indonesian UI string when the language is English; anything else as is."""
    if LANG != 'en' or not isinstance(s, str) or not s:
        return s
    if '&&' in s and s not in EN:  # a widget title / button escapes & (Qt mnemonic): translate the plain text
        return T(s.replace('&&', '&')).replace('&', '&&')
    if s in EN:
        return EN[s]
    for rx, tmpl in _PATTERNS:
        m = rx.fullmatch(s)
        if m:
            return tmpl.format(None, *[T(g) for g in m.groups()])
    return s


def translate(root):
    """Translate the texts already set on root and all its child widgets (including menu bar & actions)."""
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import (QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit, QMenu,
                                   QTabWidget, QWidget)
    for w in [root] + root.findChildren(QWidget):
        if w.isWindow() and w.windowTitle():
            w.setWindowTitle(T(w.windowTitle()))
        if w.toolTip():
            w.setToolTip(T(w.toolTip()))
        if isinstance(w, (QLabel, QAbstractButton)):
            w.setText(w.text())  # patched setText translates
        elif isinstance(w, QGroupBox):
            w.setTitle(T(w.title()))
        elif isinstance(w, QMenu):
            w.setTitle(T(w.title()))
        elif isinstance(w, QLineEdit) and w.placeholderText():
            w.setPlaceholderText(T(w.placeholderText()))
        elif isinstance(w, QComboBox):
            for i in range(w.count()):
                w.setItemText(i, T(w.itemText(i)))
        elif isinstance(w, QTabWidget):
            for i in range(w.count()):
                w.setTabText(i, T(w.tabText(i)))
    for act in root.findChildren(QAction):
        if act.text():
            act.setText(T(act.text()))


def install(lang):
    """Set the language; for English, route Qt text setters through T()."""
    global LANG
    LANG = lang if lang in NAMES else 'id'
    if LANG != 'en':
        return
    from PySide6.QtWidgets import (QAbstractButton, QComboBox, QFileDialog, QLabel, QListWidgetItem,
                                   QMessageBox, QPlainTextEdit, QStatusBar)

    def wrap_method(cls, name, arg=0):
        orig = getattr(cls, name)

        def f(self, *a, **k):
            a = list(a)
            if len(a) > arg and isinstance(a[arg], str):
                a[arg] = T(a[arg])
            return orig(self, *a, **k)
        setattr(cls, name, f)

    for cls, name, arg in ((QLabel, 'setText', 0), (QAbstractButton, 'setText', 0), (QStatusBar, 'showMessage', 0),
                           (QListWidgetItem, 'setText', 0), (QComboBox, 'addItem', 0), (QComboBox, 'insertItem', 1),
                           (QPlainTextEdit, 'appendPlainText', 0)):
        wrap_method(cls, name, arg)

    def wrap_static(cls, name, idx):
        orig = getattr(cls, name)

        def f(*a, **k):
            a = [T(x) if i in idx and isinstance(x, str) else x for i, x in enumerate(a)]
            return orig(*a, **k)
        setattr(cls, name, staticmethod(f))

    for name in ('warning', 'critical', 'question', 'information'):
        wrap_static(QMessageBox, name, (1, 2))
    for name in ('getExistingDirectory', 'getOpenFileName', 'getOpenFileNames'):
        wrap_static(QFileDialog, name, (1, 3))


if __name__ == '__main__':  # self-check of the pattern table
    LANG = 'en'
    assert T('Membuat face gagal (lihat log).') == 'Building face failed (see log).'
    assert T('── Merender preview') == '── Rendering preview'
    assert T('#1  base 100117  ·  bentuk 71.2  ·  kulit 4.0') == '#1  base 100117  ·  shape 71.2  ·  skin 4.0'
    assert T('Merender preview…') == 'Rendering preview…'
    assert T('★ utama · samping kiri · a_4.png') == '★ main · side left · a_4.png'
    assert T('D:\\x\\real    (10380 base terindeks)') == 'D:\\x\\real    (10380 bases indexed)'
    assert T('unknown text') == 'unknown text' and T('+1.5') == '+1.5'
    print('ok')
