# Technické výkresy z 3D modelu

Z STL, 3MF, OBJ nebo STEP vytvoří okótovaný technický výkres v PDF a DXF. Je určený hlavně pro díly na 3D tisk.

**[Otevřít v prohlížeči](https://kubicq.github.io/technicke-vykresy-z3D/)**. Nic se neinstaluje a model neopustí počítač, celý výpočet běží v prohlížeči.
První spuštění stáhne asi 20 MB.
Počítá se jen návštěvnost stránky přes GoatCounter, bez cookies. O modelech se nic neodesílá.

> Je to veskrze amatérský počin pro základní, jednoduché výkresy. Ale je zdarma, a to se počítá.

![Ukázka výkresu desky s dírami a drážkou](docs/ukazka.png)

- pohledy podle ISO E, řez A–A a izometrie, měřítko a formát listu se zvolí samy
- rozpozná díry, zahloubení, kapsy na matky, drážky, zaoblení a roztečné kružnice, i ze STL
- kóty jde přesunout, přepsat, skrýt a přidat vlastní; v DXF jsou lineární kóty skutečné a upravitelné
- razítko s materiálem (plasty, kovy, dřevo) a obecnou tolerancí podle něj

**Vlastní kóty:** v pravém panelu vyber typ a klikni na body ve výkresu. Chytají se středů a konců hran.
Esc výběr zruší, Delete smaže označenou kótu. Když se model změní a bod už na něm není, kóta se nenakreslí a aplikace na to upozorní.

## Místní verze pro Windows

Je rychlejší a hodí se pro velké modely. Potřebuje Python 3.10 nebo novější. Dvojklik na `spustit.bat` ji nainstaluje a otevře na http://127.0.0.1:8765.

Příkazová řádka:

```
.venv\Scripts\python -m vykres model.stl -o out --material PETG
```

## Vývoj

```
pip install -r requirements.txt pytest pytest-xdist
python -m pytest -n 4 tests
python web/build.py
python -m http.server -d dist
```

`web/build.py` sestaví statický web do `dist`. Po každé změně větve `main` ho GitHub Actions otestuje a nasadí.

| Soubor | Obsah |
|---|---|
| `vykres/geometry.py` | načtení, rozpoznání válců, kuželů, šestihranů a rovin |
| `vykres/rays.py` | viditelnost pomocí paprsků |
| `vykres/views.py` | promítání, řezy |
| `vykres/sheet.py` | výběr pohledů a řezu, kóty, rozvržení, razítko |
| `vykres/export.py` | SVG, PDF, DXF |
| `vykres/api.py` | společné rozhraní pro místní i webovou verzi |
| `vykres/app.py`, `vykres/static/` | místní server a stránka |
| `web/` | spuštění výpočtu v prohlížeči (Pyodide, occt-import-js) |

Omezení: šikmé díry se nekótují (aplikace upozorní), závity se nerozpoznávají,
sestavy se kreslí jako jeden díl bez kusovníku.

## Licence

Kód je pod licencí [MIT](LICENSE). Přiložené písmo Barlow je pod licencí SIL OFL (`vykres/pismo/Barlow-OFL.txt`).
