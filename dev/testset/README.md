# Set uji (benchmark) Okarin Face Generator

Foto pembanding untuk menilai setiap perubahan pemilihan base, rambut dan jenggot sebelum diterima
(audit 16 Nov 2026: perbaikan untuk satu foto berkali-kali menggeser hasil foto lain).
Foto di folder ini **tidak masuk git** (foto orang sungguhan); `daftar.csv` dan file ini masuk.

## Foto yang dibutuhkan (15–20, satu orang per foto)

Foto depan, wajah jelas, tidak tertutup tangan / kacamata hitam / masker. Foto 3/4 boleh sebagai tambahan
(nama file sama + `_34`). Isi tiap baris di `daftar.csv`.

| Kelompok | Jumlah | Contoh |
|---|---|---|
| Rambut lurus pendek / cepak | 2 | potongan crop, buzz cut |
| Rambut lurus sedang | 2 | menutupi telinga, belah samping |
| Rambut panjang (terurai **dan** diikat / disisir ke belakang) | 3 | seperti foto pemain & fotomu |
| Rambut keriting / afro | 2 | keriting lebat, afro pendek |
| Kepang / gimbal / twist | 2 | cornrow, dreadlocks |
| Botak / hampir botak | 1 | |
| Jenggot penuh lebat | 2 | seperti 185200 |
| Stubble tipis merata | 1 | |
| Jenggot kambing / kumis + dagu | 1 | seperti fotomu |
| Kumis saja | 1 | |
| Klimis | 1 | |
| Jenggot terang (pirang / kemerahan) | 1 | |
| Kulit gelap / terang (campur di atas) | – | usahakan beragam |

Satu foto bisa mengisi dua kelompok (mis. rambut keriting + jenggot penuh).

## Mengisi `daftar.csv`

- `foto`: nama file di folder ini.
- `rambut`, `jenggot`: kelompok di atas, bebas ditulis singkat (mis. `panjang diikat`, `kambing`).
- `donor_rambut_ok`: 1–3 ID rambut di library yang menurutmu cocok (pisahkan dengan `;`). Cari lewat tab 02 →
  *Pilih manual*. Boleh kosong bila belum sempat; nanti diisi dari lembar kontak.
- `base_jenggot_ok`: ID base jenggot yang cocok (opsional).
- `catatan`: apa saja (mis. "rambut belakang panjang tidak terlihat dari depan").
