# CapTrade – Fotoimport (ab v0.47)

1. Originalfoto möglichst gerade von oben, mit etwas Platz an allen vier Seiten.
2. Foto in EXIF-korrigierter Orientierung verwenden. Der Detektor normalisiert
   bei Bedarf auf seinen kalibrierten Arbeitsmaßstab; die Ausgabe bleibt in
   Originalpixeln. Für die App empfehlen sich Fotos um 1536 Pixel Höhe.
3. Grobe Mittelpunkte in Brett-Reihenfolge als JSON vorbereiten, oder bei einem
   regelmäßigen Brett vier Eckmittelpunkte und Reihenlängen angeben.
4. Import ausführen (Python mit numpy, scipy und Pillow):

       python tools/import_caps.py FOTO.jpeg --grid raster.json --start 557 --output fitted.json --review review.jpg

   Beispiel raster.json (Eckkoordinaten sind individuell aus dem Foto abzulesen):
   {"top_left":[100,75],"top_right":[1050,75],"bottom_left":[100,1450],"bottom_right":[1050,1450],"row_lengths":[9,10,10,10,10,10,10,10,10,10,10,10,10,10]}

   Alternativ `--seeds rows.json` mit [[ [x,y], ... ], ...]. Bei unregelmäßigen
   A4/CD-Hüllen `--no-grid --diameter 100` mit gemessenem ungefähren Durchmesser.
   Bei Bedarf korrigierte Mittelpunkte und Radius als JSON `{"557":[x,y,r]}`
   mit `--overrides` erneut einlesen. `--refined` akzeptiert vorherige Zentren.
5. Die Ausgabe und Kontrollübersicht prüfen, insbesondere die als auffällig
   markierten Positionen und abgeschnittene Ränder im Originalfoto.
6. Im App-Datensatz BOARDS/ORDER/REFINED das Brett ergänzen. REFINED enthält
   [x,y,radius] pro Position. Die Reihenfolge und existierenden Nummern müssen
   erhalten bleiben; neue Bretter hinten anhängen. Keine vorhandenen IDs löschen.

Die App nutzt denselben Ausschnitt für Liste, Detailansicht und Tauschprüfung.
Bildausschnitte werden aus dem Originalfoto berechnet. Das Tool erfindet keine
fehlenden Ränder; bei sich überdeckenden oder am Foto abgeschnittenen Korken ist
eine neue Aufnahme die beste Lösung.

Randpositionen werden automatisch erkannt: In Richtung Fotokante erhält der Ausschnitt mehr Platz. Ist die Aufnahme selbst zu knapp, wird der vorhandene Bildbereich mittig dargestellt; fehlende Teile werden nicht ergänzt. Die Vorschau verwendet diese gleiche Geometrie.
