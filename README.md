# VictoriaMetrics Anomalieerkennung mit Prophet

Erkennt Anomalien in Zeitreihen aus **VictoriaMetrics** (Cluster-Modus) mit
**Facebook Prophet** und schreibt die Ergebnisse als eigene Metriken zurück –
zur Visualisierung in Grafana und für Alerting.

## Funktionsweise

Bei jedem Durchlauf (standardmäßig alle 5 Minuten) passiert für jede
konfigurierte PromQL-Abfrage Folgendes:

1. **Daten laden** – Trainingsdaten (`training_lookback`, Standard 7 Tage) und
   die letzten 5 Minuten im 5-Minuten-Raster von *vmselect*.
2. **Training** – pro Zeitreihe (= Label-Kombination) wird ein eigenes
   Prophet-Modell mit Tages-/Wochen-Saisonalität und optionalen Feiertagen trainiert.
3. **Bewertung** – liegt der Messwert außerhalb des Konfidenzbands
   (`interval_width`, Standard 99 %), gilt er als Anomalie.
4. **Ausgabe** – Ergebnisse werden an *vminsert* geschrieben, Anomalien in
   `anomalies.log` protokolliert und optional per Webhook (z. B. Alertmanager) gemeldet.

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
(vmselect zum Lesen, vminsert zum Schreiben).

## Konfiguration

Alle Einstellungen stehen in [`vmanomaly_config.yaml`](vmanomaly_config.yaml):

| Abschnitt | Inhalt |
|---|---|
| `victoriametrics` | `read_url` (vmselect), `write_url` (vminsert), `timeout` |
| `queries` | Liste aus `name`, `promql`, `description` – eine Abfrage kann mehrere Zeitreihen liefern |
| `model` | Prophet-Parameter: `interval_width`, Saisonalitäten, `changepoint_prior_scale`, `seasonality_prior_scale`, `training_lookback`, optional `holidays` |
| `scheduler` | `interval_minutes` – Abstand zwischen den Durchläufen |
| `alerting` | Anomalie-Logdatei und Webhook |
| `writer` | Zurückschreiben an/aus, `metric_prefix` |
| `logging` | Log-Level, Format, Datei |

> Hinweis: `model.forecast_horizon` und `scheduler.start` stehen in der
> Config, werden vom Code derzeit aber nicht ausgewertet.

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
Filter über die Variablen `query_name` und `instance`.

## Weitere Dateien

| Datei | Inhalt |
|---|---|
| [`vm_anomaly_detection.ipynb`](vm_anomaly_detection.ipynb) | Früherer, eigenständiger Prototyp (Single-Node-VictoriaMetrics, Plots mit matplotlib) |
| [`prophet_und_pyod_anomalieerkennung.md`](prophet_und_pyod_anomalieerkennung.md) | Hintergrund: Methoden von Prophet, Überblick über PyOD, Vergleich und Kombination |
| `vm-anomaly-detector_1.0.0.deb` | Debian-Paket eines älteren Detektors (systemd-Timer, Config unter `/etc/default/vm_anomaly_detector`) |
| `amad_1.0.1_all.deb` | Debian-Paket *AMAD – Apache Metrics Anomaly Detector*: wertet Apache-Access-Logs aus und erkennt Anomalien mit Prophet (systemd-Service, Config unter `/etc/amad/config.yaml`) |
