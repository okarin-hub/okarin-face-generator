# Rubrik label jenis rambut (Tahap C, Target 2)

Label diisi **hanya oleh pengguna**. Isi berdasarkan foto saja. Jangan lihat label lama di `dev/testset/daftar.csv`, hasil aplikasi, atau saran Claude. Satu baris CSV = satu foto.

## Kolom `label`
| Isi | Kelas | Pakai kalau |
|---|---|---|
| **L** | Lurus / bergelombang | Helai rambut lurus, atau bergelombang lebar dan landai. Termasuk rambut pendek, cepak, klimis, disisir, atau diikat yang helainya tidak membentuk lingkaran. |
| **I** | Ikal / afro | Helai membentuk lengkungan rapat, spiral, atau lingkaran kecil, atau teksturnya kribo/afro. Termasuk rambut sangat pendek yang teksturnya tetap terlihat keriting rapat. |
| **G** | Gimbal / kepang | Dreadlock, kepang (cornrow, box braid), atau twist. Yang dinilai bentuk sambungan helainya, bukan ikalnya. |
| **X** | Tidak dinilai | Rambut tertutup topi, ikat kepala, atau tangan. Kepala botak atau dicukur habis tanpa tekstur. Foto terlalu kecil, buram, atau rambut hampir tidak terlihat. |

## Batas yang sering membingungkan
- **Bergelombang (L) atau ikal longgar (I)?** Lihat helai di atas dahi dan di samping kepala.
  - Pilih **I** kalau ada lekukan yang **berbalik arah dalam jarak kurang dari kira-kira lebar satu jari** (±2 cm), atau ada helai yang membentuk lingkaran atau spiral.
  - Pilih **L** kalau gelombangnya lebih lebar dari itu, atau hanya ujung rambut yang melengkung.
- **Rambut campuran:** misalnya atas lurus tetapi samping ikal. Pilih tekstur yang **paling banyak terlihat di atas kepala**.
- **Rambut sangat pendek:** pilih **I** kalau tekstur keritingnya tetap terlihat, misalnya bintik keriting rapat. Kalau tidak terlihat tekstur apa pun, pilih **X**.
- **Ragu di antara dua kelas:** pilih yang paling mungkin, lalu tulis `ragu` di kolom `catatan`. Jangan menebak demi melengkapi kelas.
- **Jenggot tidak dinilai.**

## Kolom lain
- **`orang`:** saran ID dari nama file atau folder. Foto dari orang yang sama **harus** memakai ID yang sama, termasuk di folder yang berbeda. Kalau sarannya salah, misalnya nama file hanya berupa angka, ganti dengan nama atau ID yang benar.
- **`upscale`:** `ya` diisi otomatis untuk foto hasil upscale. Labelnya tetap diisi seperti biasa. Foto ini tidak dipakai di uji akhir.
- **`catatan`:** bebas, misalnya `ragu`, `foto kecil`, atau `samping tertutup`.

## Kenapa dibuat begini
Pembaca rambut yang ada dilatih dari render donor, dan sering meleset di foto asli. Karena itu, label pengguna dari foto asli menjadi acuan latih **dan** uji. Rubrik ditulis sebelum pelabelan, supaya batas kelas tidak berubah sambil jalan. Aturan uji lengkapnya ada di `ROADMAP_V1_2_PROGRESS.md`, bagian "Detail Tahap C".
