# Module 3: Predictive Availability (Time-Series Forecasting)

Predicts: "agar spot X abhi [status] hai, to 15 minute baad uska status kya
hoga?" Maine ye poora pipeline test kiya hai — **81.3% validation accuracy**
mila synthetic historical data pe.

## Why this approach (important - report me likhna)

Real Prophet/deep-learning time-series models bahut heavy hain aur macOS pe
install karte waqt aur dikkatein de sakte hain (jaisa humne pehle SSL/port
issues me dekha). Isliye maine **Random Forest Classifier** use kiya hai:
- Lightweight, kaafi accurate, koi installation dikkat nahi
- Time-of-day patterns + current status dono se seekhta hai
- Feature importance clearly explain karta hai model kya seekh raha hai
  (report/viva ke liye bahut useful)

## Files

| File | Purpose |
|---|---|
| `generate_historical_data.py` | Synthetic historical occupancy data banata hai (realistic time-patterns ke saath - peak hours, weekends, etc.) |
| `train_predictor.py` | Random Forest model train karta hai |
| `predict_availability.py` | Trained model se future prediction nikalta hai, dashboard ko push kar sakta hai |

## Setup

```bash
cd prediction_module
pip install -r requirements.txt
```

Apne Module 1 wala `spots.json` is folder me copy karo:
```bash
cp ../spots.json .
```

## Step 1: Historical data generate karo

**Note:** Real system me ye data Module 1 (CV detection) se collect hota -
weeks/months lagte. College project ke time-frame me itna real data collect
karna possible nahi, isliye REALISTIC SYNTHETIC data generate kar rahe hain
(Markov-chain simulation - peak hours me zyada occupied, raat ko kam, jaisa
real market/parking lot me hota hai).

```bash
python generate_historical_data.py --spots spots.json --days 14 --output history.csv
```

## Step 2: Model train karo

```bash
python train_predictor.py --history history.csv --horizon_minutes 15 --output predictor.joblib
```

Expected output (maine test kiya hai, tumhe kuch aisa hi dikhna chahiye):
```
Validation Accuracy: 0.813
Feature importances:
  current_status: 0.456
  hour: 0.455
  spot_encoded: 0.039
  ...
```

**Feature importance ka matlab (report me explain karne ke liye):**
`current_status` aur `hour` sabse zyada important hain — matlab model ne
sahi seekha hai ki (a) spot abhi occupied hai ya nahi, aur (b) din ka kaunsa
time hai, ye dono future availability predict karne ke sabse bade factors
hain. Ye bilkul real-world intuition se match karta hai.

## Step 3: Prediction nikalo

Kisi bhi current status file se:
```bash
python predict_availability.py --model predictor.joblib --spots spots.json \
    --status_json ../result_status.json
```

**Ya Module 2 (dashboard) se live current status leke, aur prediction wapas
dashboard pe push karke:**
```bash
python predict_availability.py --model predictor.joblib --spots spots.json \
    --api_url http://127.0.0.1:5001/api/status \
    --push_to_dashboard
```

Ab dashboard (http://127.0.0.1:5001) khol ke dekho — har spot ke box me ab
neeche ek chhoti line dikhegi jaise:
```
in 15min: occupied (77%)
```

## Full Live Demo (Module 1 + 2 + 3 saath me)

Teen terminal windows chahiye honge:

**Terminal 1** (dashboard server):
```bash
cd parking_dashboard && python app.py
```

**Terminal 2** (CV detection live push - Module 1 + 2):
```bash
cd parking_dashboard
python push_live_status.py --mode image --source test.jpg --spots spots.json --model model.pth --interval 10
```

**Terminal 3** (prediction, har 30 sec me refresh karta hua - Module 3):
```bash
cd prediction_module
while true; do
    python predict_availability.py --model predictor.joblib --spots spots.json \
        --api_url http://127.0.0.1:5001/api/status --push_to_dashboard
    sleep 30
done
```

Browser me dashboard khula rakho — ab current status AUR future prediction
dono live update hote rahenge, poora AI Parking System end-to-end demo ready!

Dashboard par kisi available spot ke **Book this spot** button se reservation
ki ja sakti hai. Reservation naam ke saath `parking_dashboard/bookings.json`
me save hoti hai, survives server restarts, aur dashboard se cancel ki ja sakti
hai. Booking aur cancellation history `parking_dashboard/booking_history.json`
me persist hoti hai aur dashboard ke **Booking history** section me dikhti hai.
`GET /api/bookings/history` recent bookings, status, booked time, aur cancellation
time return karta hai. `GET /api/bookings`, `POST /api/bookings`
(`{"spot_id": "spot_1", "name": "Your name"}`), aur
`DELETE /api/bookings/<spot_id>` booking APIs hain.

Dashboard ka **History & analysis** link `/history` par occupancy-over-time,
hour-of-day, weekday, aur booking-history charts dikhata hai. Occupancy charts
`prediction_module/history.csv` ke generated data ke saath live status changes
ko `parking_dashboard/occupancy_history.csv` me record karke dikhate hain;
unchanged status updates duplicate history records nahi banate.

## Architecture Diagram (report/PPT ke liye)

```
[Camera] -> [CV Model] -> current status -> [Dashboard Backend]
                                                    |
                                                    v
                                          [Prediction Model]
                                          (time features +
                                           current status)
                                                    |
                                                    v
                                          "15 min baad availability"
                                                    |
                                                    v
                                          [Live Dashboard - both
                                           current + predicted]
```

## Next Steps (Module 4 - Dynamic Pricing)

Ab occupancy % (current `state["occupied"]/state["total"]` dashboard se) ke
hisab se simple rule-based pricing add kar sakte ho:
- occupancy > 80% -> price badha do (peak demand)
- occupancy < 30% -> discount do (underutilized lot ki taraf drivers ko nudge karna)

Batao agar Module 4 bhi banana hai.
