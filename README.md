# Okarin Face Generator (foto → face PES 2021)

Dobel-klik `run_gui.bat`. Alur: Foto → Generate → Preview → Pasang ke Game.

Riwayat pekerjaan: `CHANGELOG.md` (catat setiap perubahan di bagian **Belum dirilis**).

## Rilis (exe)
```
.venv-build\Scripts\python.exe packaging\build_release.py
```
- Versi di `version.py`; hasil di `released\OkarinFaceGenerator-v<versi>\` + ZIP; build sementara di `_build\`.
- `.venv-build` = lingkungan build terpisah (PySide6 + mediapipe + PyInstaller); `.venv` dev tidak disentuh.
- Panduan pengguna rilis: `packaging\README_RELEASE.md` (disalin sebagai README.md ke folder rilis).
- Exe: `OkarinFaceGenerator.exe` (GUI) menjalankan langkah pipeline lewat `OkarinFaceGeneratorWorker.exe --run <script>.py` (`facebuilder.py`).

## Lingkungan
- **GUI**: Python global dengan PySide6.
- **Pipeline**: `.venv` (Python 3.14 + `mediapipe==1.2.3`). Membuat ulang:
  ```
  python -m venv --without-pip .venv
  python -m pip --python .venv\Scripts\python.exe install mediapipe==1.2.3
  ```
- Model MediaPipe ada di `models\` (`face_landmarker.task`, `selfie_multiclass_256x256.tflite`).

## Library (sekali saja, bisa dilanjutkan bila terputus)
Paling mudah lewat GUI: tab **07 Pengaturan** → **Sumber base** → Tambah folder… → **Bangun / perbarui library**.
Sumber yang dicentang dan urutannya (prioritas bila ID sama) disimpan di `library\sources.json`.
```
.venv\Scripts\python.exe library.py index "<folder face\real>" library 10
.venv\Scripts\python.exe hairmatch.py index library 10
.venv\Scripts\python.exe hairmatch.py flag library samples\00000 10
```

## Command line
```
.venv\Scripts\python.exe fit.py auto foto.png work 60447 library auto
.venv\Scripts\python.exe fit.py auto depan.png work 60447 library auto --extra kiri34.png --extra kanan34.png
.venv\Scripts\python.exe export.py work\60447 "Nama" 60447 HASIL --install "<cpk root>"
.venv\Scripts\python.exe export.py --restore 60447 "<cpk root>"
```

## Modul
| File | Isi |
|---|---|
| `fpk.py`, `fmdl.py`, `ftex.py`, `facediff.py` | format file PES (FPK, model, tekstur, offset bola mata) |
| `fit.py` | pipeline foto → face (landmark, deformasi, tekstur, berewok, mata, rambut) |
| `library.py`, `hairmatch.py` | indeks & peringkat base dan rambut |
| `texproj.py`, `beard.py`, `hair.py` | proyeksi foto (opsi `DEFAULTS`, CLI `fit.py … --tex file.json`), koreksi warna kulit, hapus berewok, transplantasi rambut |
| `shape.py` | slider bentuk (mm) di atas hasil foto, re-solve cepat (`LiveShaper`); CLI: `fit.py … --sliders file.json` |
| `viewport.py` | viewport 3D OpenGL langsung (pakai `work/fitcache_<id>.npz`), mode bandingkan foto lewat kamera foto |
| `texedit.py`, `tex_editor.py` | edit tekstur ala Photoshop (stamp, haluskan, kuas warna, kulit base, kembalikan) sebagai layer `work/texedit_<id>.npz`; CLI `fit.py … --texedit` / `texedit.py bake` |
| `picker.py` | dialog pilih base / rambut manual (cari ID, mode list / grid thumbnail, pratinjau di `library/thumbs`, atau dari folder) |
| `hairshape.py` | slider bentuk rambut (panjang, volume, jambul, poni, samping, skala, panjang poni/belakang/cambang, belahan, sisir, belakang, berantakan); warna rambut di `texproj.HAIR` (+ kontras, uban; area rambut di tekstur wajah = `texproj.hair_weight`) |
| `raster.py`, `portrait.py`, `base.py` | render, preview, miniface (render 3D atau potongan foto dengan latar dihapus: `portrait.py … --photo`, `export.py … --mini`) |
| `export.py`, `gui.py` | export/install/restore, GUI |
| `lang.py` | bahasa GUI (Indonesia / English, tab 07 Pengaturan); teks sumber bahasa Indonesia, tabel `EN` + pola untuk teks dinamis |
