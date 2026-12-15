-- Tourism Experience Analytics: relational schema for the cleaned data
-- Written for SQLite (used by the app); runs on MySQL / PostgreSQL with minor type changes.

CREATE TABLE continent (
    ContinentId      INTEGER PRIMARY KEY,
    Continent        TEXT NOT NULL
);

CREATE TABLE region (
    RegionId         INTEGER PRIMARY KEY,
    Region           TEXT NOT NULL,
    ContinentId      INTEGER REFERENCES continent(ContinentId)
);

CREATE TABLE country (
    CountryId        INTEGER PRIMARY KEY,
    Country          TEXT NOT NULL,
    RegionId         INTEGER REFERENCES region(RegionId)
);

CREATE TABLE city (
    CityId           INTEGER PRIMARY KEY,
    CityName         TEXT NOT NULL,
    CountryId        INTEGER REFERENCES country(CountryId)
);

CREATE TABLE attraction_type (
    AttractionTypeId INTEGER PRIMARY KEY,
    AttractionType   TEXT NOT NULL
);

CREATE TABLE visit_mode (
    VisitModeId      INTEGER PRIMARY KEY,
    VisitMode        TEXT NOT NULL
);

CREATE TABLE attraction (
    AttractionId      INTEGER PRIMARY KEY,
    AttractionCityId  INTEGER REFERENCES city(CityId),
    AttractionTypeId  INTEGER REFERENCES attraction_type(AttractionTypeId),
    Attraction        TEXT NOT NULL,
    AttractionAddress TEXT
);

CREATE TABLE traveller (
    UserId           INTEGER PRIMARY KEY,
    ContinentId      INTEGER REFERENCES continent(ContinentId),
    RegionId         INTEGER REFERENCES region(RegionId),
    CountryId        INTEGER REFERENCES country(CountryId),
    CityId           INTEGER REFERENCES city(CityId)
);

CREATE TABLE visit (
    TransactionId    INTEGER PRIMARY KEY,
    UserId           INTEGER NOT NULL REFERENCES traveller(UserId),
    VisitYear        INTEGER NOT NULL,
    VisitMonth       INTEGER NOT NULL CHECK (VisitMonth BETWEEN 1 AND 12),
    VisitModeId      INTEGER NOT NULL REFERENCES visit_mode(VisitModeId),
    AttractionId     INTEGER NOT NULL REFERENCES attraction(AttractionId),
    Rating           INTEGER NOT NULL CHECK (Rating BETWEEN 1 AND 5)
);

CREATE INDEX idx_visit_user       ON visit(UserId);
CREATE INDEX idx_visit_attraction ON visit(AttractionId);
CREATE INDEX idx_visit_mode       ON visit(VisitModeId);
