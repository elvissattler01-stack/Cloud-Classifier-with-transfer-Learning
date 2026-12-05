# Cloud Type Classification

Ein Bildklassifikationsprojekt zur Erkennung von sieben Wolkenklassen. Das Repository enthält ein selbst entwickeltes CNN sowie eine Variante mit Transfer Learning auf Basis von EfficientNetB0.

## Daten

Die Daten stammen aus dem Kaggle-Wettbewerb [Cloud Type Classification 2](https://www.kaggle.com/competitions/cloud-type-classification2/data).

Lade die Wettbewerbsdaten nach Anmeldung bei Kaggle herunter und entpacke sie so, dass die Dateien relativ zum Projektordner diese Struktur haben:

```text
Exercise7/
├── Cloud_classifier_transfer_learning.py
├── train.csv
├── test.csv
└── clouds/
    ├── train/
    │   └── <Bilddateien>
    └── test/
        └── <Bilddateien>
```

`train.csv` muss die Spalten `id` und `label` enthalten. `test.csv` benötigt die Spalte `id`. Die Bilddateinamen in `id` müssen zu den Dateien in den jeweiligen Bildordnern passen.

> **Hinweis:** Prüfe vor dem Hochladen der Daten auf GitHub die Kaggle-Wettbewerbsregeln und die Nutzungsbedingungen. Die Bilddateien sind nicht Teil dieses Repositories und sollten normalerweise nicht mit eingecheckt werden.

## Transfer-Learning-Modell

Das Skript [`Cloud_classifier_transfer_learning.py`](Cloud_classifier_transfer_learning.py) verwendet EfficientNetB0 mit ImageNet-Vortraining:

1. EfficientNetB0 verarbeitet RGB-Bilder mit einer Größe von 224 × 224 Pixeln. Der ursprüngliche ImageNet-Klassifikationskopf wird durch einen neuen Kopf für die sieben Wolkenklassen ersetzt.
2. Zunächst wird der neue Klassifikationskopf trainiert, während der vortrainierte EfficientNet-Basisblock eingefroren ist.
3. Danach werden die oberen 30 EfficientNet-Schichten feinjustiert. Batch-Normalization-Schichten bleiben eingefroren.
4. Das Training verwendet einen stratifizierten Train-/Validierungs-Split von 80/20, Klassengewichte für unbalancierte Klassen, zufällige Bildaugmentation, Early Stopping und eine adaptive Lernratenreduktion.
5. Für die Validierungsdaten werden Classification Report und Confusion Matrix ausgegeben.

Die wichtigsten Einstellungen wie Bildgröße, Batch-Größe und Epochenzahl stehen am Anfang des Skripts.

## Installation und Ausführung

Python 3.12 wird empfohlen. Unter Windows PowerShell kann eine virtuelle Umgebung mit den getesteten TensorFlow-/Keras-Versionen eingerichtet werden:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "tensorflow==2.16.1" "keras==3.0.5" "numpy==1.26.4" pandas scikit-learn
.\.venv\Scripts\python.exe -m pip check
```

Starte das Training aus dem Projektordner:

```powershell
.\.venv\Scripts\python.exe .\Cloud_classifier_transfer_learning.py
```

Beim ersten Start benötigt Keras die vortrainierten EfficientNetB0-ImageNet-Gewichte. Sie werden bei Bedarf heruntergeladen und lokal zwischengespeichert. Für das Training ist eine GPU hilfreich, aber nicht zwingend erforderlich.

## Ausgaben

Das Skript speichert beziehungsweise erzeugt im Projektordner:

- `cloud_classifier_efficientnet.keras` – trainiertes Modell
- `submission_transfer_learning.csv` – Vorhersagen für die Testbilder, mit den Spalten `id` und `predict`
 ## Ergebnis
               precision    recall  f1-score   support

           0       0.82      0.79      0.81        29
           1       0.83      0.96      0.89        47
           2       0.88      0.81      0.84        26
           3       0.98      0.95      0.96        42
           4       0.83      1.00      0.91         5
           5       1.00      0.78      0.88        18
           6       1.00      1.00      1.00        25

    accuracy                           0.90       192
    macro avg       0.91      0.90      0.90       192
    weighted avg    0.91      0.90      0.90       192
    
    Confusion matrix:
    [[23  6  0  0  0  0  0]
     [ 0 45  2  0  0  0  0]
     [ 3  1 21  1  0  0  0]
     [ 0  0  1 40  1  0  0]
     [ 0  0  0  0  5  0  0]
     [ 2  2  0  0  0 14  0]
     [ 0  0  0  0  0  0 25]]
Die vorhandene `submit.csv` wird nicht überschrieben.


## Lizenz und Wettbewerb

Dieses Projekt wurde im Rahmen einer Lehrveranstaltung erstellt. Für die Kaggle-Daten gelten die Wettbewerbs- und Datensatzbedingungen von Kaggle. Vor einer öffentlichen Weiterverwendung oder Veröffentlichung der Daten sind diese Bedingungen zu prüfen.
