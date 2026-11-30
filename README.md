# VictoriaMetrics Anomalieerkennung mit Prophet

Erkennt Anomalien in Zeitreihen aus **VictoriaMetrics** (Single-Node oder Cluster) mit
**Facebook Prophet** und schreibt die Ergebnisse als eigene Metriken zurück –
zur Visualisierung in Grafana und für Alerting.

## Funktionsweise

Bei jedem Durchlauf (standardmäßig alle 5 Minuten) passiert für jede
konfigurierte PromQL-Abfrage Folgendes:

1. **Neue Werte laden** – lückenlos der Zeitraum seit dem letzten Durchlauf
   im Raster `evaluation.step` (Standard 1 Minute → 5 Punkte pro Durchlauf),
   um `evaluation.delay` verzögert, damit VictoriaMetrics die Daten schon hat.
2. **Modelle bereitstellen** – pro Zeitreihe (= Label-Kombination) wird ein
   Prophet-Modell mit Tages-/Wochen-Saisonalität und optionalen Feiertagen
   im Speicher gehalten. Neu trainiert wird nur für neue Zeitreihen und
   spätestens alle `model.retrain_interval` (Standard 1 Stunde), auf
   `training_lookback` (Standard 7 Tage) im Raster `training_step`.
3. **Bewertung** – liegt ein Messwert außerhalb des Konfidenzbands
   (`interval_width`, Standard 99 %), gilt er als Anomalie.
4. **Ausgabe** – Ergebnisse werden nach VictoriaMetrics geschrieben, Anomalien in
   `anomalies.log` protokolliert und optional per Webhook (z. B. Alertmanager) gemeldet.
   Schlägt das Schreiben fehl, wird das Fenster im nächsten Durchlauf erneut
   bewertet (bis maximal `evaluation.max_catchup` rückwirkend).

### Geschriebene Metriken

Alle tragen die Labels der Original-Zeitreihe plus `query="<name>"`
(Präfix über `writer.metric_prefix`, Standard `vmanomaly`):

| Metrik | Bedeutung |
|---|---|
| `vmanomaly_anomaly` | 1 = Anomalie, 0 = normal |
| `vmanomaly_score` | 0 = Wert liegt auf der Prognose, 1 = auf/außerhalb der Bandgrenze |
| `vmanomaly_deviation` | Abweichung `y − yhat` |
| `vmanomaly_yhat` | Prognosewert |
| `vmanomaly_yhat_lower` / `_upper` | Grenzen des Konfidenzbands |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Voraussetzung: Python ≥ 3.9 und erreichbare VictoriaMetrics-Endpunkte
(Single-Node: eine URL, Cluster: vmselect zum Lesen, vminsert zum Schreiben).

## Konfiguration

Alle Einstellungen stehen in [`vmanomaly_config.yaml`](vmanomaly_config.yaml):

| Abschnitt | Inhalt |
|---|---|
| `victoriametrics` | `read_url` und `write_url` (Single-Node: beide `http://<host>:8428`; Cluster: vmselect/vminsert), `timeout` |
| `queries` | Liste aus `name`, `promql`, `description` – eine Abfrage kann mehrere Zeitreihen liefern |
| `model` | Prophet-Parameter: `interval_width`, Saisonalitäten, `changepoint_prior_scale`, `seasonality_prior_scale`, `training_lookback`, `training_step`, `retrain_interval`, optional `holidays` |
| `scheduler` | `interval_minutes` – Abstand zwischen den Durchläufen |
| `evaluation` | `step` (Raster der bewerteten Punkte), `delay` (Verzögerung), `max_catchup` (maximal nachgeholter Zeitraum) |
| `alerting` | Anomalie-Logdatei und Webhook |
| `writer` | Zurückschreiben an/aus, `metric_prefix` |
| `logging` | Log-Level, Format, Datei |

## Verwendung

```bash
# Dauerbetrieb (Intervall aus der Config)
python vmanomaly.py --config vmanomaly_config.yaml

# Einmaliger Durchlauf
python vmanomaly.py --config vmanomaly_config.yaml --once

# Testlauf ohne Schreiben nach VictoriaMetrics
python vmanomaly.py --config vmanomaly_config.yaml --once --dry-run
```

Alternativ lässt sich [`vmanomaly.ipynb`](vmanomaly.ipynb) Zelle für Zelle in
Jupyter ausführen – es enthält denselben Code mit eingebetteter Konfiguration.

## Grafana-Dashboard

[`vmanomaly_dashboard.json`](vmanomaly_dashboard.json) in Grafana importieren
(*Dashboards → New → Import*) und die VictoriaMetrics-Datenquelle auswählen.
Panels: Messwert mit Prognose und Konfidenzband, Anomalie-Score,
Anomalie-Flag, Abweichung und Anzahl der Anomalien im Zeitraum.
Filter über die Variablen `query_name` und `host`.

## Weitere Dateien

| Datei | Inhalt |
|---|---|
| [`vm_anomaly_detection.ipynb`](vm_anomaly_detection.ipynb) | Früherer, eigenständiger Prototyp (Single-Node-VictoriaMetrics, Plots mit matplotlib) |
| [`prophet_und_pyod_anomalieerkennung.md`](prophet_und_pyod_anomalieerkennung.md) | Hintergrund: Methoden von Prophet, Überblick über PyOD, Vergleich und Kombination |
| `vm-anomaly-detector_1.0.0.deb` | Debian-Paket eines älteren Detektors (systemd-Timer, Config unter `/etc/default/vm_anomaly_detector`) |
| `amad_1.0.1_all.deb` | Debian-Paket *AMAD – Apache Metrics Anomaly Detector*: wertet Apache-Access-Logs aus und erkennt Anomalien mit Prophet (systemd-Service, Config unter `/etc/amad/config.yaml`) |
