"""
01_build_panel.py
Build a county-year panel (2008-2023) for the Medicaid expansion project.

Inputs (data/raw/, all downloaded from official sources; see data/SOURCES.md):
  sahie/      Census Small Area Health Insurance Estimates, 2008-2024
  laus/       USDA ERS county unemployment & median income (republished BLS LAUS), 2000-2023
  qcew/       BLS Quarterly Census of Employment and Wages, annual county files, 2008-2024
  saipe/      Census Small Area Income & Poverty Estimates, 2008-2023
  pop/        Census county population estimates, 2000-2024
  rucc/       USDA Rural-Urban Continuum Codes 2013; USDA education attainment
  kff/        Medicaid expansion implementation dates (KFF State Health Facts)

Output:
  data/processed/county_panel.csv          full panel 2008-2023, all counties
  data/processed/county_panel_main.csv     main analysis sample (2008-2019, excl. early-coverage states)
"""
import glob
import io
import os
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)
YEARS = range(2008, 2024)


def fips5(state, county):
    return pd.Series(state).astype(int).astype(str).str.zfill(2).values + \
        pd.Series(county).astype(int).astype(str).str.zfill(3).values


# ---------------------------------------------------------------- SAHIE
def load_sahie():
    frames = []
    for y in YEARS:
        with zipfile.ZipFile(os.path.join(RAW, "sahie", f"sahie-{y}-csv.zip")) as z:
            raw = z.read(z.namelist()[0]).decode("latin1")
        lines = raw.splitlines()
        start = next(i for i, l in enumerate(lines) if l.strip().lower().startswith("year,"))
        d = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str, skipinitialspace=True)
        d.columns = [c.strip().lower() for c in d.columns]
        d = d.apply(lambda s: s.str.strip())
        if "version" in d.columns and y == 2013:      # keep the updated 2013 release
            d = d[d["version"].isin(["Updated", ""]) | d["version"].isna()]
        d = d[(d.geocat == "50") & (d.racecat == "0") & (d.sexcat == "0") & (d.agecat == "1")
              & d.iprcat.isin(["0", "3"])]
        d["fips"] = fips5(d.statefips, d.countyfips)
        for c in ["nipr", "nui", "pctui", "pctui_moe"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d["year"] = y
        frames.append(d[["fips", "year", "iprcat", "nipr", "nui", "pctui", "pctui_moe"]])
    s = pd.concat(frames)
    w = s.pivot_table(index=["fips", "year"], columns="iprcat",
                      values=["pctui", "pctui_moe", "nipr", "nui"])
    w.columns = [f"{v}_{'all' if k == '0' else 'le138'}" for v, k in w.columns]
    w = w.reset_index().rename(columns={
        "pctui_le138": "uninsured_rate_le138",    # % uninsured, adults 18-64, <=138% FPL (MAIN OUTCOME)
        "pctui_all": "uninsured_rate_all",        # % uninsured, adults 18-64, all incomes
        "pctui_moe_le138": "uninsured_rate_le138_moe",
        "pctui_moe_all": "uninsured_rate_all_moe",
        "nipr_le138": "pop_18_64_le138",
        "nipr_all": "pop_18_64",
        "nui_le138": "n_uninsured_le138",
        "nui_all": "n_uninsured_all"})
    return w


# ---------------------------------------------------------------- LAUS (via USDA ERS)
def load_laus():
    d = pd.read_csv(os.path.join(RAW, "laus", "usda_unemployment_income_2000_2023.csv"), encoding="latin1")
    d = d[d.FIPS_Code % 1000 != 0]                      # counties only
    d["var"] = d.Attribute.str.rsplit("_", n=1).str[0]
    d["year"] = pd.to_numeric(d.Attribute.str.rsplit("_", n=1).str[1], errors="coerce")
    d = d[d.year.isin(YEARS) & d["var"].isin(["Civilian_labor_force", "Employed", "Unemployed", "Unemployment_rate"])]
    w = d.pivot_table(index=["FIPS_Code", "year"], columns="var", values="Value").reset_index()
    w["fips"] = w.FIPS_Code.astype(int).astype(str).str.zfill(5)
    w["year"] = w.year.astype(int)
    return w.rename(columns={"Civilian_labor_force": "labor_force", "Employed": "employed",
                             "Unemployed": "unemployed", "Unemployment_rate": "unemployment_rate"}
                    ).drop(columns="FIPS_Code")


# ---------------------------------------------------------------- QCEW
def load_qcew():
    frames = []
    for y in YEARS:
        for ind in ["10", "62"]:
            if y >= 2014:
                f = os.path.join(RAW, "qcew", f"qcew_{y}_ind{ind}.csv")
            else:
                f = glob.glob(os.path.join(RAW, "qcew", f"bulk_{y}", f"{y}.annual {ind} *.csv"))[0]
            d = pd.read_csv(f, dtype={"area_fips": str, "own_code": str, "agglvl_code": str,
                                      "industry_code": str, "disclosure_code": str})
            d["agglvl_code"] = d.agglvl_code.str.strip()
            # 70 = county, total covered, all industries; 74 = county, private, by NAICS sector
            d["own_code"] = d.own_code.str.strip()
            keep = (d.agglvl_code == "70") if ind == "10" else ((d.agglvl_code == "74") & (d.own_code == "5"))
            d = d[keep & d.area_fips.str.match(r"^\d{5}$") & ~d.area_fips.str.endswith("000")].copy()
            suppressed = d.disclosure_code.fillna("").str.strip() == "N"
            for c in ["annual_avg_emplvl", "annual_avg_wkly_wage", "annual_avg_estabs"]:
                d.loc[suppressed, c] = np.nan
            tag = "total" if ind == "10" else "health"
            d = d.rename(columns={"area_fips": "fips", "annual_avg_emplvl": f"emp_{tag}",
                                  "annual_avg_wkly_wage": f"wkly_wage_{tag}",
                                  "annual_avg_estabs": f"estabs_{tag}"})
            d["year"] = y
            frames.append(d[["fips", "year", f"emp_{tag}", f"wkly_wage_{tag}", f"estabs_{tag}"]])
    tot = pd.concat([f for f in frames if "emp_total" in f.columns])
    hlt = pd.concat([f for f in frames if "emp_health" in f.columns])
    return tot.merge(hlt, on=["fips", "year"], how="outer")


# ---------------------------------------------------------------- SAIPE
def load_saipe():
    frames = []
    for y in YEARS:
        f = os.path.join(RAW, "saipe", f"est{str(y)[2:]}all.xls")
        for h in (2, 3):
            d = pd.read_excel(f, header=h)
            if any("FIPS" in str(c) for c in d.columns):
                break
        cols = {c: c for c in d.columns}
        st = [c for c in d.columns if str(c).startswith("State FIPS")][0]
        co = [c for c in d.columns if str(c).startswith("County FIPS")][0]
        pov = [c for c in d.columns if str(c).startswith("Poverty Percent") and "All Ages" in str(c)][0]
        inc = [c for c in d.columns if str(c).startswith("Median Household Income")][0]
        d = d[pd.to_numeric(d[co], errors="coerce").fillna(0) > 0]
        out = pd.DataFrame({"fips": fips5(d[st], d[co]), "year": y,
                            "poverty_rate": pd.to_numeric(d[pov], errors="coerce").values,
                            "median_hh_income": pd.to_numeric(d[inc], errors="coerce").values})
        frames.append(out)
        del cols
    return pd.concat(frames)


# ---------------------------------------------------------------- Population
def load_pop():
    out = []
    for f, yrs in [("co-est00int-tot.csv", range(2008, 2010)),
                   ("co-est2019-alldata.csv", range(2010, 2020)),
                   ("co-est2024-alldata.csv", range(2020, 2024))]:
        d = pd.read_csv(os.path.join(RAW, "pop", f), encoding="latin1")
        d = d[d.SUMLEV == 50]
        d["fips"] = fips5(d.STATE, d.COUNTY)
        m = d.melt(id_vars="fips", value_vars=[f"POPESTIMATE{y}" for y in yrs],
                   var_name="year", value_name="population")
        m["year"] = m.year.str[-4:].astype(int)
        out.append(m)
    return pd.concat(out)


# ---------------------------------------------------------------- Time-invariant covariates
def load_static():
    r = pd.read_excel(os.path.join(RAW, "rucc", "ruralurbancodes2013.xls"))
    r["fips"] = r.FIPS.astype(str).str.zfill(5)
    r = r[["fips", "RUCC_2013"]].rename(columns={"RUCC_2013": "rucc_2013"})
    r["rural"] = (r.rucc_2013 >= 4).astype(int)            # nonmetro = RUCC 4-9
    e = pd.read_csv(os.path.join(RAW, "rucc", "usda_education_1970_2023.csv"), encoding="latin1")
    e = e[e.Attribute.isin(["Percent of adults with a bachelor's degree or higher, 2008-12",
                            "Percent of adults who are not high school graduates, 2008-12"])]
    e = e.pivot_table(index="FIPS Code", columns="Attribute", values="Value").reset_index()
    e.columns = ["fips", "pct_bachelors_2008_12", "pct_no_hs_2008_12"]
    e["fips"] = e.fips.astype(int).astype(str).str.zfill(5)
    return r.merge(e, on="fips", how="outer")


# ---------------------------------------------------------------- Treatment
def load_treatment():
    t = pd.read_csv(os.path.join(RAW, "kff", "medicaid_expansion_dates.csv"), dtype={"state_fips": str})
    return t[["state_fips", "state_abbr", "state_name", "treat_year", "implementation_date",
              "early_coverage_exclude", "early_option_2010_2011"]]


def build_state_monthly():
    """Monthly seasonally adjusted state unemployment rates (FRED series {ST}UR) for the forecasting module."""
    frames = []
    for f in sorted(glob.glob(os.path.join(RAW, "laus_state", "*UR.csv"))):
        d = pd.read_csv(f)
        d.columns = ["date", "unemployment_rate"]
        d["state_abbr"] = os.path.basename(f)[:2]
        frames.append(d)
    s = pd.concat(frames)
    s.to_csv(os.path.join(OUT, "state_unemployment_monthly.csv"), index=False)
    print(f"State monthly unemployment: {len(s):,} rows, {s.state_abbr.nunique()} states, "
          f"{s.date.min()} to {s.date.max()}")


def main():
    build_state_monthly()
    sahie, laus, qcew, saipe, pop, static, treat = (load_sahie(), load_laus(), load_qcew(),
                                                    load_saipe(), load_pop(), load_static(), load_treatment())
    for name, d in [("SAHIE", sahie), ("LAUS", laus), ("QCEW", qcew), ("SAIPE", saipe), ("POP", pop)]:
        print(f"{name:6s} rows={len(d):7d} counties={d.fips.nunique():5d} years={d.year.min()}-{d.year.max()}")

    p = sahie.merge(laus, on=["fips", "year"], how="left") \
             .merge(qcew, on=["fips", "year"], how="left") \
             .merge(saipe, on=["fips", "year"], how="left") \
             .merge(pop, on=["fips", "year"], how="left") \
             .merge(static, on="fips", how="left")
    p["state_fips"] = p.fips.str[:2]
    p = p.merge(treat, on="state_fips", how="left")
    p = p[p.state_abbr.notna()]                              # 50 states + DC (drops territories)

    # derived variables
    p["treat_year"] = p.treat_year.fillna(0).astype(int)    # 0 = never treated (Callaway-Sant'Anna convention)
    p["expansion_state"] = (p.treat_year > 0).astype(int)
    p["post"] = ((p.treat_year > 0) & (p.year >= p.treat_year)).astype(int)
    p["event_time"] = np.where(p.treat_year > 0, p.year - p.treat_year, np.nan)
    p["health_emp_per_1000"] = 1000 * p.emp_health / p.population
    p["emp_pop_ratio"] = 100 * p.employed / p.population
    p["log_health_emp"] = np.log(p.emp_health.where(p.emp_health > 0))
    p["log_health_wage"] = np.log(p.wkly_wage_health.where(p.wkly_wage_health > 0))
    p["log_median_income"] = np.log(p.median_hh_income)
    p["county_id"] = p.fips.astype(int)

    p = p.sort_values(["fips", "year"])
    p.to_csv(os.path.join(OUT, "county_panel.csv"), index=False)

    # main analysis sample: 2008-2019; drop states with pre-2014 comparable adult coverage;
    # states expanding after 2019 are treated as not-yet-treated (= controls) within this window
    m = p[(p.year <= 2019) & (p.early_coverage_exclude == 0)].copy()
    m.loc[m.treat_year > 2019, ["treat_year", "expansion_state", "post"]] = 0
    m["event_time"] = np.where(m.treat_year > 0, m.year - m.treat_year, np.nan)
    # balanced on the main outcome
    full = m.groupby("fips").uninsured_rate_le138.apply(lambda s: s.notna().sum() == 12)
    m = m[m.fips.isin(full[full].index)]
    m.to_csv(os.path.join(OUT, "county_panel_main.csv"), index=False)

    print(f"\nFull panel : {len(p):,} rows, {p.fips.nunique():,} counties, {p.year.min()}-{p.year.max()}")
    print(f"Main sample: {len(m):,} rows, {m.fips.nunique():,} counties, {m.state_abbr.nunique()} states, 2008-2019")
    print("Counties by expansion cohort (main sample):")
    print(m.drop_duplicates("fips").treat_year.value_counts().sort_index().rename({0: "never/not-by-2019"}))
    print("\nMissing share in main sample:")
    print(m[["uninsured_rate_le138", "unemployment_rate", "emp_health", "wkly_wage_health",
             "poverty_rate", "median_hh_income", "population", "rucc_2013"]].isna().mean().round(3))


if __name__ == "__main__":
    main()
