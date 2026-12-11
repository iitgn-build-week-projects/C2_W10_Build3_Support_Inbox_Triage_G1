# Data audit

Owner: Data and Evaluation Team  
Due: Stage 1 gate, Monday 7 December 2026, 23:59 IST.

## 1. Sources and licences

The project uses the following datasets:

| Source | Download source | Licence | Rows received | Purpose |
|---|---|---|---:|---|
| Banking77 train | PolyAI Banking77 repository | Original dataset licence | 10,003 | Training and validation |
| Banking77 test | PolyAI Banking77 repository | Original dataset licence | 3,080 | Frozen evaluation |
| CLINC150 | Original CLINC150 dataset repository | Original dataset licence | 1,200 OOS examples | OOS training, validation and frozen testing |

### Dataset usage

- Banking77 training data is divided into training and validation subsets.
- CLINC150 OOS training contributes 100 examples to training.
- CLINC150 OOS validation contributes 100 examples to validation.
- The frozen test contains all 3,080 Banking77 test messages and 300 CLINC150 OOS test messages.
- The remaining CLINC150 OOS test messages are not included in the frozen test.

The original dataset sources are used to maintain provenance, version consistency and licensing transparency. Using arbitrary copies from other websites could introduce modified data, different versions or unclear licensing conditions.

The dataset preparation and verification workflow was implemented using `client/build_data.py` and `src/create_splits.py`.

## 2. Counts and balance

### Dataset counts

The following counts were obtained from the completed data preparation and split-generation process.

| Dataset | Banking77 rows | CLINC150 OOS rows | Total rows |
|---|---:|---:|---:|
| Training | 8,006 | 100 | 8,106 |
| Validation | 1,997 | 100 | 2,097 |
| Frozen test | 3,080 | 300 | 3,380 |

Additional field evaluation datasets:

| Dataset | Rows | Purpose |
|---|---:|---|
| Field sample A | 360 | Evaluation on messages from other writers |
| Field sample B | 40 | Team-collected messages, independently labelled twice |

### Training and validation structure

Both training and validation CSV files contain:

| Property | Training | Validation |
|---|---:|---:|
| Rows | 8,106 | 2,097 |
| Columns | 2 | 2 |
| Column names | `text`, `label` | `text`, `label` |
| Unique labels | 78 | 78 |
| OOS examples | 100 | 100 |
| Missing text values | 0 | 0 |
| Missing label values | 0 | 0 |

The 78 labels consist of 77 Banking77 intents and one additional `oos` label.

### Intent and queue balance

The Banking77 training data contains 77 distinct intents. The official queue mapping is applied to map these intents into the bank's operational queues.

The smallest and largest five intents and the resulting queue distributions are calculated from the generated training and frozen-test datasets. These distributions are used to identify underrepresented intents and queues.

A small queue can cause the model to learn fewer examples of its patterns, potentially resulting in lower recall and more incorrect routing.

## 3. Message length

Message length is measured in words using the text field of the dataset.

The following statistics are used to understand the variation in customer-message length:

- Shortest message.
- Median message length.
- 95th percentile message length.
- Longest message.

Short messages may contain insufficient information to identify an intent reliably. Long messages may contain multiple details or requests and require careful classification.

The system should not make unreliable predictions for empty or insufficiently informative messages. Such messages should be rejected or directed to human review according to the routing policy.

The five shortest and five longest messages are also inspected to understand unusual input patterns.

## 4. Repeats and conflicts

### Normalisation method

Before comparing messages, the project uses the normalisation function implemented in `client/accept.py`.

```python
def norm(text):
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^a-z0-9 ]", " ", text.lower())
    ).strip()
```

The function:
- Converts text to lowercase.
- Removes punctuation and other non-alphanumeric characters.
- Replaces consecutive whitespace with a single space.
- Removes leading and trailing whitespace.

This ensures that differences in capitalisation, punctuation and spacing do not hide duplicate messages.

### Repeated texts inside training

The official leakage checker reported:

| Finding | Count |
|---|---:|
| Repeated texts inside training | 29 |

These 29 repetitions are recorded as an audit finding, not a leakage-check failure.

Repeated messages with the same intent may represent legitimate repeated examples. Repeated messages with different intent labels may indicate ambiguous or conflicting annotations.

The repetitions are investigated before any removal decision is made. The team will avoid deleting legitimate examples without evidence and will document the final treatment of same-label and conflicting-label duplicates in `docs/DECISIONS.md`.

## 5. Overlaps between sets

### Split-generation method

The split-generation script is `src/create_splits.py`.

The Banking77 training dataset is divided using:

- Method: `StratifiedGroupKFold`.
- Number of folds: 5.
- Shuffling: Enabled.
- Random seed: 42.
- Grouping: Normalised message text.

Grouping by normalised text keeps repeated messages together rather than allowing equivalent messages to be distributed across training and validation.

CLINC150 OOS examples are then added to their designated sets:
- 100 OOS training examples to training.
- 100 OOS validation examples to validation.

### Official leakage-check results

The following command was executed from the `client` directory:

```powershell
python accept.py leaks --train ../data/splits/train.csv --val ../data/splits/val.csv
```

Actual output:

```text
Leak check: 8106 training rows, 2097 validation rows
(text compared after lower-casing and removing punctuation)
-------------------------------------------------------------------------------------------------
Validation rows whose text also appears in training: 0   PASS
Rows of field_a.csv that appear in training: 0   PASS
Repeated texts inside training: 29   (for your data audit)
Training texts that also appear in the frozen test: 18
(decide what to do, and record it)
-------------------------------------------------------------------------------------------------
Leak check passed
```

### Interpretation

| Check | Result | Status |
|---|---:|---|
| Training-validation overlap | 0 | PASS |
| Training-Field A overlap | 0 | PASS |
| Repeated texts in training | 29 | Audit finding |
| Training-frozen-test overlap | 18 | Investigated and documented |
| Official leakage check | Passed | PASS |

### Training-frozen-test overlap

The checker identified 18 normalised texts appearing in both training and the frozen test.

These overlaps are recorded transparently because they may affect the interpretation of frozen-test performance.

The frozen test is a protected evaluation dataset. Its original contents must not be modified, and it must never be used for training, model selection or threshold tuning.

The 18 overlapping examples are investigated by comparing their messages and labels. Any decisions about training-side duplicates are recorded separately. The original frozen-test file and its expected SHA-256 integrity check are preserved.

## 6. A 50-message read for label quality

A manual label-quality review is used to determine whether the supplied intent labels correctly represent the meaning of customer messages.

The procedure is:

1. Randomly select 50 messages from the training dataset using a fixed random seed.
2. Have two team members independently review all 50 messages.
3. Each reviewer marks each message as agree, disagree or unsure.
4. Use `client/queues.md` and the official queue mapping to assess the labels.
5. Compare the reviews and identify disagreements.

The review helps identify ambiguous messages, incorrect labels and intent definitions that may overlap.

Label disagreements are important because the model is evaluated against the supplied labels. Incorrect or ambiguous annotations can make a model appear less accurate even when its prediction is reasonable.

## 7. What the data lacks for an Indian bank

Banking77 and CLINC150 are general banking and customer-service datasets. They do not necessarily represent the full range of language and payment terminology used by Indian banking customers.

Potential coverage gaps include:

| Category | Examples |
|---|---|
| Payment systems | UPI, IMPS, NEFT, RTGS |
| Payment applications | PhonePe, Google Pay, Paytm, BHIM |
| Currency | INR, rupees, paise |
| Banking terminology | IFSC, UPI ID, VPA, NPCI |
| Languages | Hindi, Gujarati and other Indian languages |
| Common requests | Failed UPI transactions, pending transfers, incorrect UPI payments, QR payment failures |
| Local banking context | Aadhaar-linked accounts, PAN-related requests and regional banking services |

These terms and scenarios are considered when evaluating the coverage of the training data.

### Field sample B

Field sample B consists of 40 messages collected by the team and labelled twice.

It is used to assess whether the system handles realistic Indian banking language and customer requests that may not be sufficiently represented in the public datasets.

Particular attention is given to:
- UPI-related queries.
- Regional and mixed-language messages.
- Local banking terminology.
- Unusual customer phrasing.
- Requests that may not fit the existing intent categories.

A high rate of incorrect routing, uncertainty or disagreement between human reviewers would indicate that the model needs further improvement.

Field sample B remains separate from training and validation.

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| Use Banking77 as the primary intent dataset | Record dataset choice and source | Data team |
| Include CLINC150 OOS training examples | Record the use of 100 OOS training examples | Data team |
| Include CLINC150 OOS validation examples | Record the use of 100 OOS validation examples | Data team |
| Use grouped stratified splitting | Record five-fold strategy, seed 42 and text grouping | Data and Evaluation team |
| Preserve training-validation separation | Record zero-overlap leakage-check result | Data and Evaluation team |
| Investigate 29 repeated training texts | Record duplicate and conflicting-label analysis | Data team |
| Investigate 18 training-frozen-test overlaps | Record overlap analysis and final handling decision | Data and Evaluation team |
| Preserve frozen-test integrity | Record SHA-256 protection and evaluation policy | Evaluation team |
| Keep Field A and Field B separate | Record field-evaluation data separation | Evaluation team |
| Review Indian banking language coverage | Record Field B findings and coverage gaps | Field collection team |

---

## Final audit summary

The data preparation and split-generation workflow has been completed using `client/build_data.py` and `src/create_splits.py`.

The resulting training and validation datasets have the expected columns, label structure and OOS examples. The official leakage checker reports zero training-validation overlap and zero training-Field A overlap.

Two findings require transparent treatment:
- 29 repeated texts within training.
- 18 overlapping texts between training and the frozen test.

These findings are retained in the audit rather than hidden or silently removed. The frozen test remains protected and its original integrity is preserved.

The datasets are prepared for the next stage of model development: baseline training, validation evaluation, threshold selection, error analysis and field-sample evaluation.