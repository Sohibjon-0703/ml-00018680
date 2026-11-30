# How This Project Works: A Plain-Language Guide

This guide explains the project to someone with no background in machine learning or in the data.
It answers four questions:

1. What are we predicting, and from what information?
2. What data do we use, which years, and how are the two datasets joined?
3. How did we explore the data (EDA), and which columns did we drop?
4. How are the models trained and tested?

---

## 1. The big picture

When someone calls 999 about a fire or emergency in London, the **London Fire Brigade (LFB)** sends fire
engines. The LFB has a target: **the first fire engine should arrive within 6 minutes** (360 seconds) of
the call.

About **one in three** incidents misses that target.

**Our question:** *At the moment a call comes in, can we estimate how likely it is that the first fire
engine will arrive late?*

This is a **yes/no prediction** (in machine-learning terms, *binary classification*):

| Answer | Meaning |
|---|---|
| **1 = late** | The first engine took **more than 360 seconds** |
| **0 = on time** | The first engine took **360 seconds or less** |

**Why it is useful:** fire-service planners can see *where* and *when* the target is likely to be
missed, and why. For example, it is missed when the local station's engine is already busy elsewhere, or
when the incident is far from any station. That helps them decide where to place engines, when to move
engines to cover busy areas, and how to staff busy periods. It supports planning; it does not replace the
real dispatch system.

---

## 2. The data

### 2.1 Two datasets that describe the same incidents

Both come from the **London Datastore** (run by the Greater London Authority) under the **Open
Government Licence v2**, which means anyone can use them with attribution.

| Dataset | One row = | Example of what it contains |
|---|---|---|
| **Incident records** | one incident (one emergency) | when the call came in, type of property, borough, location, **how long the first engine took to arrive** |
| **Mobilisation records** | one fire engine sent to an incident | which station the engine came from, when it was sent, when it arrived, when it left |

An incident can have **several** fire engines sent to it, so one incident can have several rows in the
mobilisation records. On average there are **1.56 engines per incident**. Most incidents get one, and a
few large fires get more (the maximum is 14).

Think of it like a restaurant: the **incident table** is the list of orders, and the **mobilisation
table** is the list of waiters who went to each table. One order can involve several waiters.

### 2.2 The files are split by years: which ones we use

The LFB publishes each dataset as several files covering different year ranges. We downloaded all of
them, but **we only use data from January 2024 onwards**:

| File | Years covered | Used? |
|---|---|---|
| Incidents 2009–2017 (.csv) | 2009–2017 | ❌ Not used |
| Incidents 2018–2023 (.xlsx) | 2018–2023 | ❌ Not used |
| **Incidents 2024 onwards (.xlsx)** | **Jan 2024 – Oct 2026** | ✅ **Used** (one file, all years we need) |
| Mobilisations 2009–2014 (.xlsx) | 2009–2014 | ❌ Not used |
| Mobilisations 2015–2020 (.xlsx) | 2015–2020 | ❌ Not used |
| **Mobilisations 2021–2024 (.csv)** | 2021–2024 | ✅ **Used, but only the 2024 rows** |
| **Mobilisations 2025 onwards (.csv)** | **Jan 2025 – Oct 2026** | ✅ **Used** |

**How the files are combined:**
* **Incidents:** the "2024 onwards" file already covers January 2024 to October 2026, so it is used as it is.
* **Mobilisations:** the two files are **stacked on top of each other** (2021–2024 file + 2025-onwards
  file), and then only rows from 2024 onwards are kept. Now both datasets cover the same period.

**Why only 2024 onwards?**
* **It is current.** Traffic, the station network and working practices changed over 15 years, and
  2020–2021 were affected by the pandemic. Recent data reflects how things work now.
* **It is enough.** It contains about **398,000 incidents** and **592,000 engine dispatches** (after
  removing duplicates), plenty to train reliable models.
* **It is manageable.** It runs on a laptop in minutes, and a compact version fits in the online app.

### 2.3 How the two datasets are joined

Both tables share the column **`IncidentNumber`**, a unique ID for each incident (e.g. `000008-01012024`).
This is the **key** used to link them.

**Before joining, we removed duplicates.** Every engine dispatch has its own ID (`ResourceMobilisationId`).
**3,253 dispatches appear twice** in the LFB's published files. This is an error in the source data, not
caused by stacking the two files (they share no IDs). Left in, they would make a station look busier than
it was, because the same engine would be counted twice. They were removed first. (They were also behind
the misleading maximum of 88 engines at one incident; after removal it is 14.)

Then we checked the link:

| Check | Result |
|---|---|
| Is `IncidentNumber` unique in the incident table? | ✅ Yes, 0 duplicates |
| Incidents that have at least one engine record | **94.7%** |
| Engine records that match an incident | **99.6%** |

The mobilisation table is used in **two** ways.

**Way 1: summarise, then attach (a "left join").**
Because one incident can have many engine rows, joining the tables directly would duplicate incidents.
So we first **count per incident** (how many engines were sent, from how many stations) and then attach
those counts to the incident table. A *left join* keeps every incident, even the 5% with no engine
record.

```
Mobilisations (many rows per incident)        Incidents (one row per incident)
IncidentNumber  Station                        IncidentNumber  Borough   ...
000008-...      Finchley    ─┐                 000008-...      Barnet    ...
000008-...      Hendon      ─┴─► count = 2 ──► 000008-...      Barnet    ... n_mobilised = 2
```

These counts are only used for **exploring** the data. They are **not** given to the model, because
they are only known *after* the incident (see Section 3.3).

**Way 2: work out how busy the local station is when the call arrives (the important one).**
For every incident, we look at the engine records of **other** incidents and count how many engines from
the incident's **home station** were already out (sent, and not yet left their incident) at the exact
moment of the call. This becomes the feature **`station_busy`**.

> Example: a call comes in at 15:00 in the Finchley area. At 15:00, Finchley's engine is still at another
> incident that started at 14:40. So `station_busy = 1`, and an engine from a station further away will
> probably have to come, so the risk of being late goes up.

This turned out to be the **single most important predictor** in the model:

| Home-station engines already out | Incidents | Share late |
|---|---|---|
| 0 | 332,713 | 30.5% |
| 1 | 35,230 | about 59% |
| 2 or more | 5,400 | about 74% |

**Is that a problem?** No. It is not cheating: it only uses *other* incidents' engines that were already
out before the call, which a real control room knows at that moment. As a check, a model trained
**without** it still works, but it is weaker (ROC-AUC 0.757 instead of 0.79).

**Do we keep only the first engine?** No. The table above is a *count*: one number per incident, built
from all relevant engine records. Together with Way 1, the data stays at **one row per incident**. The
first engine's arrival time (the answer we predict) comes from the incident table, and we checked it
matches the first engine in the mobilisation table in 100% of cases.

### 2.4 A data problem we found and fixed: the time-zone mismatch

While joining, we noticed that from **April to October**, engines appeared to be sent **one hour before
the 999 call was made**, which is impossible.

**Cause:** the incident table records times in **UK local time** (which switches to British Summer Time
in summer), while the mobilisation table records times in **GMT** (which never changes).

**Fix:** we converted all call times to GMT/UTC. After the fix, the gap between the call and the first
engine being sent is about 0 minutes in every month. Without this fix, the "how busy is the station"
feature would have been wrong for half the year.

| Month | Gap before fix | Gap after fix |
|---|---|---|
| January | −0.2 min | −0.2 min |
| June | **−60.2 min** ❌ | −0.2 min ✅ |
| November | 0.0 min | 0.0 min |

---

## 3. Exploring and cleaning the data (EDA)

**EDA (Exploratory Data Analysis)** means looking at the data carefully *before* building any model: what
it contains, what is missing, what looks wrong, and which factors seem to matter.

### 3.1 What we looked at

| Step | What we did | What we learned |
|---|---|---|
| **Shape and types** | Counted rows and columns, checked each column's data type | 397,903 incidents × 39 columns. Some number-like columns are really IDs (e.g. `UPRN`). |
| **Summary statistics** | Mean, median, standard deviation, variance, min/max | Average first-engine time is about 330 s (5.5 min). The median is 310 s. |
| **Missing values** | % missing per column, and *why* it is missing | Location is hidden for homes (privacy). Some fields only apply to certain incident types. |
| **The target** | Histogram and box plot of arrival times | **33.5% are late.** A few impossible values (under 30 s). The maximum is capped at 1200 s (20 min). |
| **Late rate by time** | Hour of day, day of week | Worst in the afternoon (~39%), best late in the evening (~26%). This follows road traffic. |
| **Late rate by place** | Borough, property type, a map of London | Central boroughs are rarely late (Kensington & Chelsea 18.5%); outer ones often are (Hillingdon 53%). |
| **Correlation matrix** | How strongly numeric columns move together | No single raw number predicts lateness well, so new features were needed. It also exposed "leaky" columns (Section 3.3). |

### 3.2 Cleaning: rows removed

| Step | Rows removed | Why |
|---|---|---|
| Duplicate engine dispatches (mobilisation table) | 3,253 dispatches | Same engine counted twice (Section 2.3) |
| Start (incidents after join) | — | 397,903 incidents |
| No arrival time recorded | **20,804** | No answer to learn from (e.g. the engine was cancelled on the way). Guessing it would invent data. |
| Arrival time under 30 seconds | **3,675** | Physically impossible (call → send engine → drive), so a recording error |
| Duplicate rows | 0 | None found |
| Ambiguous time when clocks go back | 76 | During the repeated hour in October the true time cannot be known |
| **Final clean dataset** | | **373,348 incidents** (33.8% late) |

Missing *text* values (e.g. property category in 52 rows) were filled with `"Unknown"` instead of
removing the rows.

### 3.3 Columns we did NOT give to the model, and why

The most important rule: **the model may only use information that is known at the moment the call
comes in.** Anything recorded later would be "cheating". This is called **data leakage**. A model that
cheats looks excellent in testing but is useless in real life.

| Column(s) dropped | Why |
|---|---|
| `SecondPumpArriving_AttendanceTime`, `SecondPumpArriving_DeployedFromStation` | About the *second* engine, so known only after the event |
| `NumPumpsAttending`, `NumStationsWithPumpsAttending`, `PumpCount`, `n_mobilised`, `n_stations_mobilised` | How big the response became, known only after the event |
| `PumpMinutesRounded`, `Notional Cost (£)` | How long engines stayed and what it cost, known only afterwards |
| `FirstPumpArriving_DeployedFromStation` | Which station *actually* got there first is part of the outcome |
| Mobilisation times for the same incident (`TurnoutTimeSeconds`, `TravelTimeSeconds`, `DelayCode_Description`) | These add up to the arrival time itself, so they *are* the answer |
| `IncidentGroup`, `StopCodeDescription`, `SpecialServiceType` | Decided **after arrival** (e.g. "false alarm" is only confirmed when the crew gets there) |
| `NumCalls` | Number of calls about the incident. People keep calling while they wait, so late incidents collect more calls. The lateness causes this value, not the other way round. |
| `FirstPumpArriving_AttendanceTime` | This **is** the answer. It is used only to create the late/on-time label. |
| `IncidentNumber`, `UPRN`, `USRN`, `Postcode_full`, `Latitude`, `Longitude`, `Easting_m`, `Northing_m` | IDs, or exact locations that are **hidden for homes** (62% missing). The rounded location (always available) is used instead. |
| `IncGeo_WardName`, `IncGeo_WardCode`, `IncGeo_WardNameNew` | ~690 small areas: too detailed. Location is already covered by coordinates, borough and station area. |
| `IncGeo_BoroughCode`, `ProperCase`, `FRS`, `CalYear`, `DateOfCall`, `TimeOfCall`, `HourOfCall`, `Postcode_district` | Duplicates of other columns (e.g. code vs name), the same value in every row (`FRS` = London), or replaced by cleaner versions (time features below) |

---

## 4. What the model uses to predict: the features

The model receives **19 inputs** for each incident, all known when the call arrives. Some come straight
from the data; others we **created** (*feature engineering*).

### 4.1 Straight from the data (categories)

| Feature | Example | Why it matters |
|---|---|---|
| `IncGeo_BoroughName` | Hillingdon | Outer boroughs are much more often late |
| `IncidentStationGround` | Finchley | Which fire station's area the incident is in |
| `PropertyCategory` | Dwelling, Road Vehicle, Outdoor | Roads and open land are harder to reach |
| `PropertyType_grouped` | "Purpose Built Flats 4–9 storeys" | More detailed property type. Rare types (fewer than 300 cases) are grouped as "Other", reducing 283 types to 74. |
| `AddressQualifier` | "Correct incident location" | Whether the address given is exact or approximate |

### 4.2 Created by us

| Feature | What it is | Why it matters |
|---|---|---|
| `station_busy` | Engines from the home station already out at the moment of the call | ⭐ **Most important.** If the local engine is busy, one from further away must come. |
| `dist_nearest_station_km` | Distance to the nearest fire station | ⭐ 2nd most important. Further means longer drive. |
| `dist_home_station_km` | Distance to the station that covers this area | ⭐ 3rd most important |
| `home_is_nearest` | Is the area's own station also the nearest one? (1/0) | Sometimes another station is actually closer |
| `ground_calls_60m` | Incidents in the same station area in the last hour | Local busy periods |
| `london_calls_60m` | Incidents across all of London in the last hour | City-wide busy periods |
| `hour_sin`, `hour_cos` | Hour of the call, written as a position on a clock face | Traffic varies by hour. This encoding tells the model that 23:00 and 00:00 are neighbours. |
| `weekday`, `month`, `is_weekend`, `is_night` | Calendar information | Patterns by day and season |
| `easting_km`, `northing_km` | Rounded map coordinates (in km) | Exact position within London |

**How we got station locations:** the data does not say where the fire stations are. So we estimated
each station's position as the middle point of the incidents its engines reached **fastest** (within a
minute or two, so they must have been very close to the station). We used only training data for this.
This gives 103 points: the 102 LFB stations plus **Esher**, a Surrey fire station that sometimes
arrives first at incidents on London's southern border. On a map they spread realistically across London
(see `reports/figures/stations.png`).

* **Code:** notebook Section C3, the cell starting `# --- Distance features: station locations estimated from TRAINING data only ---`
* **Stored results:** `models/evaluation.json` → `station_locations` (the app's Predict page uses them)
* **Limitation:** these are estimates. Real station addresses are public and could be used to check them
  (future work).

---

## 5. Training and testing the models

### 5.1 Which years train the model and which test it

We split the data **by time**, the way the model would be used in real life: learn from the past,
predict the future.

```
 Jan 2024 ─────────────────────── Sep 2025 │ Oct ── Dec 2025 │ Jan ──────────── Oct 2026
            FIT (learn)                    │   VALIDATION    │        TEST
            222,643 incidents              │ 32,912 incidents│   117,793 incidents
 └──────────── TRAINING DATA: 2024–2025 (255,555 incidents) ─┘   never seen during training
```

| Part | Period | Purpose |
|---|---|---|
| **Fit** | Jan 2024 – Sep 2025 | The models learn patterns from this |
| **Validation** | Oct – Dec 2025 | Used to choose each model's yes/no cut-off (Section 5.3) |
| **Test** | **Jan – Oct 2026** | The final exam: data the models have **never seen** |

**Why not mix the years randomly?** We tested both ways with the same model:

| Split | ROC-AUC | PR-AUC |
|---|---|---|
| Random (shuffled) | 0.793 | 0.681 |
| By time (ours) | 0.791 | 0.698 |

The scores are similar, so a random split would not have badly inflated the results here. We still split
by time because:
* **It matches real use.** The model is trained on the past and used on future calls.
* **It reveals change over time.** 2026 has more late incidents (36%) than 2024–25 (33%), and the time
  split shows the model still holds up.
* **No future information can sneak in.** Station locations and the grouping of rare property types are
  learned from the training years only. With a random split, test-period data would leak into them.

**Isn't 33% late an imbalance problem?** It is a *mild* imbalance (about 1 late for every 2 on time).
Imbalance becomes serious at something like 1 in 20. We handled it by judging models with metrics that
focus on the late class (PR-AUC, recall, F1) rather than accuracy, by letting the tuning try class weights
(which give the late class more weight), and by choosing the cut-off on validation data (Section 5.3).
Creating artificial examples (e.g. SMOTE) was not needed.

### 5.2 The models

We compared three different methods against a "do-nothing" baseline:

| Model | How it works (simply) |
|---|---|
| **Baseline** | Always says "on time". Any useful model must beat this. |
| **Logistic Regression** | Adds up weighted factors ("+ a bit for afternoon, + a lot if far away"). Simple and easy to explain. |
| **Random Forest** | Hundreds of decision trees ("if busy and > 2 km then …") that vote. Captures combinations of factors. |
| **LightGBM** | Decision trees built one after another, each fixing the previous one's mistakes. Usually the strongest for table data. |

Each model has settings (*hyperparameters*, e.g. how deep the trees are). We tried many combinations
automatically (**random search**) and checked each with **time-ordered cross-validation**: train on
earlier months, check on later months, repeated 3 times. All of this ran on the laptop's CPU in about
13 minutes.

### 5.3 From probability to a yes/no answer

Each model outputs a **probability**, e.g. "42% chance of being late". To turn that into late / on time,
we need a cut-off. Instead of assuming 50%, we picked for each model the cut-off that gives the best
balance between catching late incidents and avoiding false alarms (the best **F1 score**) on the
**validation** months. For LightGBM the cut-off is about **30%**.

### 5.4 Results on the 2026 test data

| Model | ROC-AUC | PR-AUC | Catches late (Recall) | Alerts that are correct (Precision) | F1 |
|---|---|---|---|---|---|
| Baseline | 0.500 | 0.363 | 0% | — | 0.000 |
| Logistic Regression | 0.771 | 0.657 | 72% | 57% | 0.635 |
| Random Forest | 0.784 | 0.689 | 72% | 58% | 0.644 |
| **LightGBM (chosen)** | **0.790** | **0.697** | **73%** | **58%** | **0.648** |

**How to read this:**
* **ROC-AUC:** if you pick one late and one on-time incident at random, how often does the model give
  the late one a higher risk? 0.5 is guessing, 1.0 is perfect. **0.79 is good.**
* **Recall 73%:** of all incidents that really were late, the model flagged 73%.
* **Precision 58%:** of all incidents the model flagged, 58% really were late. Is that good? Flagging
  incidents at random would give 36% (the share that are late), so the model is 1.6 times better than
  chance. Among the 10% of incidents it rates riskiest, about 84% really were late. Precision can also be
  raised by using a higher cut-off: at 50%, about 72% of alerts are correct, but only about half of late
  incidents are caught. For planning, the overall ranking quality matters more than one cut-off.
* **LightGBM was chosen** because it scored best on the main metrics, trains in seconds, and its saved
  file is small (0.56 MB), so the online app loads it quickly.

**What drives the predictions:** most important is whether the **local station's engines are busy**,
then **distance to the nearest and home stations**, then **time of day**. Put simply: *the 6-minute
target is missed when the local engine is already out, or the incident is far from any station.*

**Limitations:** some delays cannot be predicted from call-time information, such as live traffic, road
closures, or where an engine happens to be on the road. That is why the score is 0.79 and not close to
1.0.

---

## 6. Where everything is

| What | Where |
|---|---|
| All the analysis and model training | `notebooks/MLDA_CW1_00018680.ipynb` |
| Figures for the report | `reports/figures/` |
| Saved final model (LightGBM) | `models/final_model.joblib` |
| Results, curves and importance | `models/evaluation.json` |
| Cleaned data used by the app | `data/processed/incidents_clean.parquet` |
| Interactive web app | `app/` (run with `uv run streamlit run app/Home.py`) |
| Raw downloaded files (not on GitHub, too large) | `data/raw/` |

## Glossary

| Term | Meaning |
|---|---|
| **Feature** | An input the model uses (e.g. hour of the call) |
| **Target / label** | What we want to predict (late or on time) |
| **Join** | Linking two tables using a shared ID column |
| **Left join** | A join that keeps every row of the main table, even with no match |
| **Data leakage** | Accidentally giving the model information it would not have in real life |
| **Training / test set** | Data used to learn / data kept aside to check the model fairly |
| **Hyperparameters** | A model's settings, chosen before training (e.g. tree depth) |
| **Cross-validation** | Checking a model several times on different slices of the training data |
| **ROC-AUC / PR-AUC** | Scores for how well a model ranks risky cases above safe ones |
| **Precision / Recall** | Share of alerts that are correct / share of real late cases that were caught |
