# Raw data

Put the nine files of the Tourism Dataset here (Excel or CSV):

| File | Contents |
| --- | --- |
| Transaction | TransactionId, UserId, VisitYear, VisitMonth, VisitMode, AttractionId, Rating |
| User | UserId, ContinentId, RegionId, CountryId, CityId |
| City | CityId, CityName, CountryId |
| Type | AttractionTypeId, AttractionType |
| Mode | VisitModeId, VisitMode |
| Continent | ContinentId, Continent |
| Country | CountryId, Country, RegionId |
| Region | RegionId, Region, ContinentId |
| Item (or Updated_Item) | AttractionId, AttractionCityId, AttractionTypeId, Attraction, AttractionAddress |

File names only need to contain the table name (for example `Transaction.xlsx` or `Updated_Item.xlsx`).
Column names are matched regardless of case and spacing.
