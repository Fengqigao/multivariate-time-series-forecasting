# Dataset format

Two Excel workbooks (first worksheet) are required. Use the source from the original Data folder, not the redundant root-level copy.

## Union2021-2022.xlsx

15-minute observations, 35,040 recorded rows, 2021-08-01 00:15 through 2022-08-01 00:00. The source contains additional columns not used by this code.

| Column | Meaning |
|---|---|
| Timestamp | Local acquisition timestamp |
| Union.Electrical Demand Real Power(kW) | Real power, kW |
| Union.Electrical Demand Reactive Power(kVAr) | Reactive power, kVAr |

The alternate header with a space before "(kVAr)" is accepted. Source ordering is retained; four repeated clock labels on 2021-11-07 and four missing clock labels on 2022-03-13 are consistent with daylight-saving transitions. No timezone metadata was supplied.

## UNT Class status with temp.xlsx

366 daily rows, 2021-08-01 to 2022-08-01 inclusive.

| Column | Meaning |
|---|---|
| Date | Calendar date (daily join key) |
| Class Status | Numeric class schedule indicator |
| Temp_F | Daily temperature, degrees Fahrenheit |
| Season | Winter, Spring, Summer, Autumn (V2/V3 only) |

Original season encoding: Winter=0, Spring=1, Summer=2, Autumn=3. The source join is a left join on calendar date; class status and season gaps are filled with 0 and temperature is forward-filled. Remaining non-finite values are rejected. Date keys must be unique in the daily workbook.

The repository preserves the input workbooks verbatim. The original project used UNT campus building measurements, UNT academic-calendar records and Denton temperature records. The project author has indicated that the UNT data may be shared. Source calendar/weather PDFs are not redistributed in this package.
