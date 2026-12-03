# Automatska detekcija pneumonije na rendgenskim snimcima grudnog koša

Projekat iz predmeta Veštačka inteligencija u medicini, Elektronski fakultet u Nišu.

## Sadržaj repozitorijuma

- **projekat.ipynb**: ceo tok rada: učitavanje i priprema podataka, treniranje četiri modela (jednostavna CNN, ResNet-50, DenseNet-121, EfficientNet-B0), evaluacija, Grad-CAM i izvoz modela u aplikaciju.
- **requirements.txt**: spisak biblioteka potrebnih za pokretanje.
- **modeli/**: istrenirani modeli i istorija treniranja (gubitak i AUC po epohama).
- **rezultati/**: grafici i tabele sa rezultatima: raspodela podataka, krive učenja, ROC krive, konfuziona matrica, analiza praga, rezultati po podgrupama i Grad-CAM mape.
- **primeri_snimaka/**: nekoliko RTG snimaka sa i bez pneumonije za isprobavanje aplikacije.
- **pneumonija_app/**: veb aplikacija u Streamlitu:
  - `app.py`: interfejs (učitavanje snimka, nalaz, skala verovatnoće, Grad-CAM, podešavanja);
  - `image_utils.py`: čitanje i priprema snimka (PNG, JPG, DICOM);
  - `model_utils.py`: učitavanje modela, ansambl i Grad-CAM;
  - `model/`: modeli i podešavanja (prag, siva zona) koje aplikacija koristi.

Podaci (RSNA Pneumonia Detection Challenge) nisu u repozitorijumu zbog veličine. Preuzimaju se sa Kaggla.

## Pokretanje aplikacije

    cd pneumonija_app
    streamlit run app.py
