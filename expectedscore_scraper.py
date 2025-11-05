from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests import Session

try:  # NumPy is optional so that --help works without heavy deps
    import numpy as np
except ImportError:  # pragma: no cover - exercised in dependency-light envs
    np = None  # type: ignore

try:  # scikit-learn is optional for the same reason
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, log_loss
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when deps missing
    CalibratedClassifierCV = None  # type: ignore
    RandomForestClassifier = None  # type: ignore
    LogisticRegression = None  # type: ignore
    accuracy_score = None  # type: ignore
    f1_score = None  # type: ignore
    log_loss = None  # type: ignore
    train_test_split = None  # type: ignore
    StandardScaler = None  # type: ignore
    SKLEARN_AVAILABLE = False

SCRIPT_DIR = Path(__file__).resolve().parent

DIVISION_URL = "https://expectedscore.com/division/england/premier-league/"
LOGIN_URL = "https://expectedscore.com/login"
PAYLOAD_URL = "https://expectedscore.com/local/ajax/get.php?page=xg"

SEASONS = [
    "2025/2026",
    "2024/2025",
    "2023/2024",
    "2022/2023",
    "2021/2022",
    "2020/2021",
    "2019/2020",
    "2018/2019",
    "2017/2018",
    "2016/2017",
]

METRIC_NAMES = ["xG", "xG90", "last 5", "0.3 max", "Power rank", "0.3 power"]
SCOPES = ["All games", "Home", "Away"]

OUTDIR = Path("expectedscore_epl")
DEFAULT_COOKIES_PATH = Path("cookies.txt")
LEGACY_COOKIE_NAMES = (
    Path("expectedscore.com_cookies.txt"),
    Path("expectedscore.cookies.txt"),
)

LOGGER = logging.getLogger("expectedscore")


class LoginError(RuntimeError):
    """Raised when authentication cannot be performed."""


def netscape_line(cookie: Dict[str, Any]) -> str:
    domain = cookie.get("domain", "")
    tailmatch = "TRUE" if domain.startswith(".") else "FALSE"
    path = cookie.get("path", "/")
    secure = "TRUE" if cookie.get("secure") else "FALSE"
    expires = cookie.get("expires")
    expires = "0" if expires in (None, "") else str(int(expires))
    name = cookie.get("name", "")
    value = cookie.get("value", "")
    return "\t".join([domain, tailmatch, path, secure, expires, name, value])


def save_cookies(session: Session, path: Path) -> None:
    lines = ["# Netscape HTTP Cookie File"]
    for cookie in session.cookies:
        lines.append(
            netscape_line(
                {
                    "domain": cookie.domain,
                    "path": cookie.path,
                    "secure": cookie.secure,
                    "expires": cookie.expires or 0,
                    "name": cookie.name,
                    "value": cookie.value,
                }
            )
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def load_cookies(path: Path) -> List[Dict[str, Any]]:
    cookies: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        domain, tailmatch, cookie_path, secure, expires, name, value = line.split("\t")
        cookies.append(
            {
                "domain": domain,
                "path": cookie_path,
                "secure": secure.upper() == "TRUE",
                "expires": int(expires) if expires and expires.isdigit() else None,
                "name": name,
                "value": value,
            }
        )
    return cookies


def apply_cookies(session: Session, cookies: Iterable[Dict[str, Any]]) -> None:
    for cookie in cookies:
        session.cookies.set(
            cookie.get("name"),
            cookie.get("value"),
            domain=cookie.get("domain"),
            path=cookie.get("path", "/"),
        )


def _is_logged_in(html: str) -> bool:
    lower = html.lower()
    return any(token in lower for token in ("logout", "profile", "cabinet"))


def login_with_requests(session: Session, username: str, password: str) -> None:
    LOGGER.info("Attempting credential-based login via requests session")
    login_page = session.get(LOGIN_URL, timeout=30)
    login_page.raise_for_status()
    soup = BeautifulSoup(login_page.text, "html.parser")

    form = soup.find("form")
    payload: Dict[str, Any] = {}
    if form:
        for inp in form.find_all("input"):
            name = inp.get("name")
            if not name:
                continue
            payload[name] = inp.get("value", "")

    if "email" in payload or soup.select('input[name="email"]'):
        payload["email"] = username
    if "username" in payload or soup.select('input[name="username"]'):
        payload["username"] = username

    payload["password"] = password
    if "submit" not in payload:
        payload["submit"] = "1"

    response = session.post(LOGIN_URL, data=payload, timeout=30, allow_redirects=True)
    response.raise_for_status()

    if not _is_logged_in(response.text):
        # some flows redirect to another page after login
        follow_up = session.get(DIVISION_URL, timeout=30)
        if not _is_logged_in(follow_up.text):
            raise LoginError("AUTH FAILED: unable to authenticate with provided credentials")


def verify_authentication(session: Session) -> bool:
    try:
        resp = session.get(DIVISION_URL, timeout=30)
        resp.raise_for_status()
    except Exception as exc:
        LOGGER.warning("Failed to verify authentication: %s", exc)
        return False
    return _is_logged_in(resp.text)


def _discover_cookie_path(requested: Optional[Path]) -> Optional[Path]:
    """Return the first existing cookie file among known candidates."""

    candidates: List[Path] = []

    if requested:
        if requested.exists():
            return requested
        LOGGER.warning("Cookie file %s does not exist", requested)
        candidates.append(requested)

    candidates.append(DEFAULT_COOKIES_PATH)
    candidates.extend(LEGACY_COOKIE_NAMES)

    for candidate in candidates:
        locations = [candidate]
        if not candidate.is_absolute():
            locations.append(SCRIPT_DIR / candidate)
        for location in locations:
            if location.exists():
                LOGGER.info("Discovered cookie jar at %s", location)
                return location

    return None


def initialise_session(
    username: Optional[str],
    password: Optional[str],
    cookies_path: Optional[Path],
    session_cookie: Optional[str],
) -> Tuple[Session, str]:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/118.0 Safari/537.36"
            )
        }
    )

    cookies_loaded = False
    source = ""

    if session_cookie:
        LOGGER.info("Applying session cookie supplied via CLI/environment")
        session.cookies.set(
            "PHPSESSID",
            session_cookie,
            domain=".expectedscore.com",
            path="/",
        )
        cookies_loaded = True
        source = "session-cookie"

    discovered = _discover_cookie_path(cookies_path)
    save_target = cookies_path or discovered or DEFAULT_COOKIES_PATH
    if discovered:
        LOGGER.info("Loading cookies from %s", discovered)
        apply_cookies(session, load_cookies(discovered))
        cookies_loaded = True
        source = "cookies"

    authenticated = verify_authentication(session) if cookies_loaded else False

    if not authenticated:
        if not username or not password:
            raise LoginError(
                "Valid credentials or cookies are required. Provide --username/--password, "
                "--session-cookie, or place a cookies.txt (expectedscore.com_cookies.txt) alongside the script."
            )
        login_with_requests(session, username, password)
        authenticated = verify_authentication(session)
        if not authenticated:
            raise LoginError("Authentication failed after credential login")
        if save_target:
            LOGGER.info("Saving refreshed cookies to %s", save_target)
            save_cookies(session, save_target)
        source = "credentials"
    elif session_cookie and save_target:
        LOGGER.info("Persisting provided session cookie to %s", save_target)
        save_cookies(session, save_target)

    if not source:
        source = "cookies"

    return session, source


@dataclass
class SeasonPayload:
    season_label: str
    season_id: str
    raw: Dict[str, Any]


class ExpectedScoreClient:
    def __init__(self, session: Session):
        self.session = session

    def fetch_season_map(self) -> Dict[str, str]:
        LOGGER.info("Fetching season selector from %s", DIVISION_URL)
        resp = self.session.get(DIVISION_URL)
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to load division page: HTTP {resp.status_code}")
        soup = BeautifulSoup(resp.text, "html.parser")
        options = soup.select("select.active-selector option")
        mapping: Dict[str, str] = {}
        for option in options:
            label = option.text.strip()
            value = option.get("value") or ""
            if label and value:
                mapping[label] = value
        return mapping

    def fetch_payload(self, season_id: str) -> Dict[str, Any]:
        LOGGER.debug("Requesting payload for season_id=%s", season_id)
        resp = self.session.post(PAYLOAD_URL, params={"method": "getallbyseason", "season": season_id})
        if resp.status_code != 200:
            raise RuntimeError(f"Payload request failed for season {season_id}: HTTP {resp.status_code}")
        try:
            return resp.json()
        except ValueError as exc:
            raise RuntimeError(f"Invalid JSON payload for season {season_id}") from exc


class DataExtractor:
    METRIC_HINTS: Dict[str, List[List[str]]] = {
        "xG": [["xg"], ["expected", "goal"]],
        "xG90": [["xg90"]],
        "last 5": [["last", "5"], ["l5"], ["lfive"], ["form"]],
        "0.3 max": [["0.3", "max"], ["03", "max"]],
        "Power rank": [["power", "rank"], ["powerrank"]],
        "0.3 power": [["0.3", "power"], ["03", "power"]],
    }

    SCOPE_HINTS: Dict[str, List[str]] = {
        "All games": ["all", "total", "overall"],
        "Home": ["home"],
        "Away": ["away"],
    }

    SCORE_KEYS = (
        ("result.first", "result.second"),
        ("score.home", "score.away"),
        ("results.home", "results.away"),
    )

    DATE_FIELDS = ["dateMatch", "date", "kickoff", "match_date"]
    URL_FIELDS = ["url", "link", "match_url", "href"]

    def __init__(self) -> None:
        self.team_lookup: Dict[str, Dict[str, str]] = defaultdict(dict)

    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        return pd.json_normalize(df.to_dict(orient="records"), sep=".") if isinstance(df, pd.DataFrame) else df

    def _extract_team_identity(self, commands: List[Dict[str, Any]], season: str) -> None:
        mapping = self.team_lookup[season]
        for cmd in commands:
            team_id = self._find_first_value(cmd, ["team_id", "teamId", "id", "ID", "command_id", "clubId"])
            team_name = self._find_first_value(cmd, ["team", "name", "team_name", "club", "title"])
            if team_id is not None and team_name:
                mapping[str(team_id)] = str(team_name)
            nested = self._find_first_dict(cmd, ["team", "club", "command"])
            if nested:
                nested_id = self._find_first_value(nested, ["id", "team_id", "clubId"])
                nested_name = self._find_first_value(nested, ["name", "title"])
                if nested_id is not None and nested_name:
                    mapping[str(nested_id)] = str(nested_name)

    @staticmethod
    def _find_first_value(container: Dict[str, Any], keys: Iterable[str]) -> Optional[Any]:
        for key in keys:
            if key in container and container[key] not in (None, ""):
                return container[key]
        return None

    @staticmethod
    def _find_first_dict(container: Dict[str, Any], keys: Iterable[str]) -> Optional[Dict[str, Any]]:
        for key in keys:
            value = container.get(key)
            if isinstance(value, dict):
                return value
        return None

    def parse_standings(self, payload: Dict[str, Any], season: str) -> pd.DataFrame:
        commands = payload.get("commands", [])
        if not isinstance(commands, list) or not commands:
            return pd.DataFrame()

        self._extract_team_identity(commands, season)
        flat = pd.json_normalize(commands, sep=".")

        id_col = self._choose_column(flat.columns, ["team_id", "teamId", "id", "ID", "command_id", "clubId"])
        name_col = self._choose_column(flat.columns, ["team", "name", "team_name", "club", "title"])
        if id_col is None or name_col is None:
            return pd.DataFrame()

        base = flat[[id_col, name_col]].rename(columns={id_col: "team_id", name_col: "team"})
        base["team_id"] = base["team_id"].astype(str)

        records: List[pd.DataFrame] = []
        for metric, keyword_groups in self.METRIC_HINTS.items():
            for scope, scope_keywords in self.SCOPE_HINTS.items():
                col = self._find_metric_column(flat.columns, keyword_groups, scope_keywords)
                if not col:
                    continue
                values = pd.to_numeric(flat[col], errors="coerce")
                if values.isna().all():
                    continue
                subset = base.copy()
                subset["value"] = values
                subset["metric"] = metric
                subset["scope"] = scope
                subset["season"] = season
                records.append(subset)

        if not records:
            return pd.DataFrame()

        standings = pd.concat(records, ignore_index=True)
        return standings

    def _choose_column(self, columns: Iterable[str], hints: Iterable[str]) -> Optional[str]:
        lowered = {col.lower(): col for col in columns}
        for hint in hints:
            for col in columns:
                if hint.lower() in col.lower():
                    return col
        for hint in hints:
            if hint.lower() in lowered:
                return lowered[hint.lower()]
        return None

    def _find_metric_column(
        self, columns: Iterable[str], metric_keywords: List[List[str]], scope_keywords: List[str]
    ) -> Optional[str]:
        candidates: List[str] = []
        for col in columns:
            lower = col.lower()
            if not any(scope in lower for scope in scope_keywords):
                continue
            if any(all(keyword in lower for keyword in group) for group in metric_keywords):
                candidates.append(col)
        if not candidates:
            return None
        candidates.sort(key=lambda c: len(c))
        return candidates[0]

    def parse_matches(self, payload: Dict[str, Any], season: str) -> pd.DataFrame:
        matches = payload.get("matches", [])
        if not isinstance(matches, list) or not matches:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        team_map = self.team_lookup.get(season, {})
        for match in matches:
            if not isinstance(match, dict):
                continue

            commands = match.get("commands") or {}
            home_id, away_id = None, None
            home_name = self._find_first_value(commands, ["home", "first"])
            away_name = self._find_first_value(commands, ["away", "second"])

            if isinstance(home_name, dict):
                home_id = self._find_first_value(home_name, ["id", "team_id", "clubId"])
                home_name = self._find_first_value(home_name, ["name", "title"])
            if isinstance(away_name, dict):
                away_id = self._find_first_value(away_name, ["id", "team_id", "clubId"])
                away_name = self._find_first_value(away_name, ["name", "title"])

            if home_id is None:
                inferred = self._find_first_value(commands, ["home_id", "first_id"])
                if inferred is not None:
                    home_id = inferred
            if away_id is None:
                inferred = self._find_first_value(commands, ["away_id", "second_id"])
                if inferred is not None:
                    away_id = inferred

            if home_name is None and home_id is not None:
                home_name = team_map.get(str(home_id))
            if away_name is None and away_id is not None:
                away_name = team_map.get(str(away_id))

            result = match.get("result") or {}
            score_home = self._find_first_value(result, ["first", "home"])
            score_away = self._find_first_value(result, ["second", "away"])

            if score_home in ("", None):
                for first_key, second_key in self.SCORE_KEYS:
                    score_home = match
                    for part in first_key.split("."):
                        score_home = score_home.get(part) if isinstance(score_home, dict) else None
                    score_away = match
                    for part in second_key.split("."):
                        score_away = score_away.get(part) if isinstance(score_away, dict) else None
                    if score_home is not None or score_away is not None:
                        break

            home_xg = self._find_first_value(match, ["homeXg", "xgHome", "home_xg"])
            away_xg = self._find_first_value(match, ["awayXg", "xgAway", "away_xg"])

            kickoff = None
            for field in self.DATE_FIELDS:
                value = match.get(field)
                if value:
                    kickoff = self._parse_date(value)
                    if kickoff:
                        break

            match_url = None
            for field in self.URL_FIELDS:
                value = match.get(field)
                if value:
                    match_url = value
                    break
            if match_url and match_url.startswith("/"):
                match_url = f"https://expectedscore.com{match_url}"

            match_type = "result"
            try:
                if score_home is None or score_away is None:
                    match_type = "upcoming"
                else:
                    score_home = int(score_home)
                    score_away = int(score_away)
            except (TypeError, ValueError):
                match_type = "upcoming"
                score_home = None
                score_away = None

            rows.append(
                {
                    "season": season,
                    "type": match_type,
                    "home_id": str(home_id) if home_id is not None else None,
                    "away_id": str(away_id) if away_id is not None else None,
                    "home": home_name,
                    "away": away_name,
                    "score_home": score_home,
                    "score_away": score_away,
                    "home_xg": _to_float(home_xg),
                    "away_xg": _to_float(away_xg),
                    "kickoff": kickoff.isoformat() if kickoff else None,
                    "match_url": match_url,
                }
            )

        return pd.DataFrame(rows)

    def _parse_date(self, value: Any) -> Optional[datetime]:
        if not isinstance(value, str):
            return None
        value = value.strip()
        for fmt in ("%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None


def _to_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


class FeatureBuilder:
    def __init__(self, standings: pd.DataFrame, matches: pd.DataFrame) -> None:
        self.standings = standings
        self.matches = matches

    def build_feature_frame(self) -> pd.DataFrame:
        if self.standings.empty or self.matches.empty:
            return pd.DataFrame()

        standings = self.standings.copy()
        standings["team_key"] = standings["team"].str.lower()
        pivot = (
            standings.pivot_table(
                index=["season", "team_key"],
                columns=["metric", "scope"],
                values="value",
                aggfunc="first",
            )
            .reset_index()
        )
        pivot.columns = [
            "season" if col == "season" else "team_key" if col == "team_key" else f"{col[0]}__{col[1]}"
            for col in pivot.columns
        ]

        prepared = []
        for _, row in self.matches.iterrows():
            if row.get("type") != "result":
                continue
            if row.get("home") is None or row.get("away") is None:
                continue

            home_key = str(row["home"]).lower()
            away_key = str(row["away"]).lower()
            season = row["season"]

            home_stats = pivot[(pivot["season"] == season) & (pivot["team_key"] == home_key)]
            away_stats = pivot[(pivot["season"] == season) & (pivot["team_key"] == away_key)]
            if home_stats.empty or away_stats.empty:
                continue
            features = home_stats.iloc[0, 2:] - away_stats.iloc[0, 2:]
            feature_dict = {f"diff__{col}": features[col] for col in features.index}
            feature_dict["home_xg"] = row.get("home_xg")
            feature_dict["away_xg"] = row.get("away_xg")
            feature_dict["home_advantage"] = 1.0
            feature_dict["season"] = season
            feature_dict["kickoff"] = row.get("kickoff")
            feature_dict["match_url"] = row.get("match_url")
            feature_dict["home"] = row.get("home")
            feature_dict["away"] = row.get("away")

            score_home, score_away = row.get("score_home"), row.get("score_away")
            if score_home is None or score_away is None:
                continue
            if score_home > score_away:
                outcome = "home"
            elif score_home < score_away:
                outcome = "away"
            else:
                outcome = "draw"
            feature_dict["target"] = outcome
            prepared.append(feature_dict)

        return pd.DataFrame(prepared)

    def build_upcoming_features(self) -> pd.DataFrame:
        if self.standings.empty or self.matches.empty:
            return pd.DataFrame()

        standings = self.standings.copy()
        standings["team_key"] = standings["team"].str.lower()
        pivot = (
            standings.pivot_table(
                index=["season", "team_key"],
                columns=["metric", "scope"],
                values="value",
                aggfunc="first",
            )
            .reset_index()
        )
        pivot.columns = [
            "season" if col == "season" else "team_key" if col == "team_key" else f"{col[0]}__{col[1]}"
            for col in pivot.columns
        ]

        rows = []
        for _, row in self.matches.iterrows():
            if row.get("type") != "upcoming":
                continue
            home = row.get("home")
            away = row.get("away")
            if home is None or away is None:
                continue
            season = row["season"]
            home_stats = pivot[(pivot["season"] == season) & (pivot["team_key"] == str(home).lower())]
            away_stats = pivot[(pivot["season"] == season) & (pivot["team_key"] == str(away).lower())]
            if home_stats.empty or away_stats.empty:
                continue
            diff = home_stats.iloc[0, 2:] - away_stats.iloc[0, 2:]
            feature_dict = {f"diff__{col}": diff[col] for col in diff.index}
            feature_dict["home_xg"] = row.get("home_xg")
            feature_dict["away_xg"] = row.get("away_xg")
            feature_dict["home_advantage"] = 1.0
            feature_dict["season"] = season
            feature_dict["kickoff"] = row.get("kickoff")
            feature_dict["match_url"] = row.get("match_url")
            feature_dict["home"] = home
            feature_dict["away"] = away
            rows.append(feature_dict)
        return pd.DataFrame(rows)


@dataclass
class ModelReport:
    logistic_accuracy: Optional[float]
    logistic_log_loss: Optional[float]
    logistic_macro_f1: Optional[float]
    forest_accuracy: Optional[float]
    forest_log_loss: Optional[float]
    forest_macro_f1: Optional[float]
    feature_importances: Dict[str, float]

    def to_json(self) -> str:
        return json.dumps(
            {
                "logistic": {
                    "accuracy": self.logistic_accuracy,
                    "log_loss": self.logistic_log_loss,
                    "macro_f1": self.logistic_macro_f1,
                },
                "random_forest": {
                    "accuracy": self.forest_accuracy,
                    "log_loss": self.forest_log_loss,
                    "macro_f1": self.forest_macro_f1,
                    "feature_importances": self.feature_importances,
                },
            },
            indent=2,
        )


if np is not None and SKLEARN_AVAILABLE:

    class ModelTrainer:
        def __init__(self, df: pd.DataFrame) -> None:
            self.df = df.copy()
            self.scaler = StandardScaler()
            self.logistic: Optional[LogisticRegression] = None
            self.calibrated_rf: Optional[CalibratedClassifierCV] = None

        def _prepare_matrix(self) -> Tuple["np.ndarray", "np.ndarray", List[str]]:
            feature_cols = [
                col
                for col in self.df.columns
                if col.startswith("diff__") or col in {"home_xg", "away_xg", "home_advantage"}
            ]
            X = self.df[feature_cols].fillna(0.0).to_numpy(dtype=float)
            y = self.df["target"].to_numpy()
            return X, y, feature_cols

        def train(self) -> Tuple[ModelReport, Optional[CalibratedClassifierCV]]:
            if self.df.empty:
                return ModelReport(None, None, None, None, None, None, {}), None

            X, y, feature_cols = self._prepare_matrix()
            if len(np.unique(y)) < 3:
                LOGGER.warning("Not enough class variety for multi-class training.")
                return ModelReport(None, None, None, None, None, None, {}), None

            X = self.scaler.fit_transform(X)
            seasons = self.df["season"].unique()
            valid_season = None
            if len(seasons) >= 2:
                valid_season = sorted(seasons)[-2]
            train_mask = self.df["season"] != valid_season if valid_season else np.full(len(self.df), True)
            valid_mask = ~train_mask if valid_season else np.full(len(self.df), False)

            if valid_mask.sum() == 0:
                train_mask, valid_mask = train_test_split(
                    np.arange(len(self.df)), test_size=0.2, random_state=42
                )
            else:
                train_mask = np.where(train_mask)[0]
                valid_mask = np.where(valid_mask)[0]

            X_train, y_train = X[train_mask], y[train_mask]
            X_valid, y_valid = X[valid_mask], y[valid_mask]

            logistic = LogisticRegression(max_iter=2000, multi_class="multinomial", class_weight="balanced")
            logistic.fit(X_train, y_train)
            self.logistic = logistic

            def evaluate(model, X_eval, y_eval) -> Tuple[float, float, float]:
                preds = model.predict(X_eval)
                proba = model.predict_proba(X_eval)
                return (
                    accuracy_score(y_eval, preds),
                    log_loss(y_eval, proba),
                    f1_score(y_eval, preds, average="macro"),
                )

            logistic_metrics = evaluate(logistic, X_valid, y_valid)

            rf = RandomForestClassifier(
                n_estimators=400,
                max_depth=None,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            rf.fit(X_train, y_train)
            calibrated = CalibratedClassifierCV(rf, method="sigmoid", cv=3)
            calibrated.fit(X_train, y_train)
            self.calibrated_rf = calibrated
            forest_metrics = evaluate(calibrated, X_valid, y_valid)

            importances = dict(zip(feature_cols, rf.feature_importances_))
            report = ModelReport(
                logistic_accuracy=float(logistic_metrics[0]),
                logistic_log_loss=float(logistic_metrics[1]),
                logistic_macro_f1=float(logistic_metrics[2]),
                forest_accuracy=float(forest_metrics[0]),
                forest_log_loss=float(forest_metrics[1]),
                forest_macro_f1=float(forest_metrics[2]),
                feature_importances={k: float(v) for k, v in importances.items()},
            )
            return report, calibrated

        def predict_upcoming(self, upcoming: pd.DataFrame, model: CalibratedClassifierCV) -> pd.DataFrame:
            if upcoming.empty:
                return pd.DataFrame()
            feature_cols = [
                col for col in upcoming.columns if col.startswith("diff__") or col in {"home_xg", "away_xg", "home_advantage"}
            ]
            if not feature_cols:
                return pd.DataFrame()
            X = upcoming[feature_cols].fillna(0.0).to_numpy(dtype=float)
            X = self.scaler.transform(X)
            proba = model.predict_proba(X)
            classes = list(model.classes_)
            proba_df = pd.DataFrame(proba, columns=[f"p_{cls}" for cls in classes])
            result = pd.concat([upcoming.reset_index(drop=True), proba_df], axis=1)
            probability_cols = [col for col in result.columns if col.startswith("p_")]
            result["top_probability"] = result[probability_cols].max(axis=1)
            result["implied_edge_top"] = result["top_probability"] - (1.0 / len(probability_cols))
            return result

else:

    class ModelTrainer:
        def __init__(self, df: pd.DataFrame) -> None:
            self.df = df.copy()

        def train(self) -> Tuple[ModelReport, Optional[CalibratedClassifierCV]]:
            missing = []
            if np is None:
                missing.append("NumPy")
            if not SKLEARN_AVAILABLE:
                missing.append("scikit-learn")
            LOGGER.warning(
                "Skipping model training because %s not available.",
                ", ".join(missing) if missing else "required dependencies are",
            )
            return ModelReport(None, None, None, None, None, None, {}), None

        def predict_upcoming(self, upcoming: pd.DataFrame, model: Optional[CalibratedClassifierCV]) -> pd.DataFrame:
            return pd.DataFrame()


def run_pipeline(
    username: Optional[str],
    password: Optional[str],
    cookies_path: Optional[Path],
    session_cookie: Optional[str],
) -> None:
    OUTDIR.mkdir(exist_ok=True)

    session, auth_source = initialise_session(username, password, cookies_path, session_cookie)
    client = ExpectedScoreClient(session)
    extractor = DataExtractor()

    season_map = client.fetch_season_map()
    ordered_map = {season: season_map.get(season) for season in SEASONS if season in season_map}
    payloads: List[SeasonPayload] = []
    for season, season_id in ordered_map.items():
        if not season_id:
            LOGGER.warning("No season ID for %s", season)
            continue
        try:
            raw = client.fetch_payload(season_id)
            payloads.append(SeasonPayload(season, season_id, raw))
        except Exception as exc:
            LOGGER.error("Failed to fetch season %s: %s", season, exc)

    standings_frames: List[pd.DataFrame] = []
    matches_frames: List[pd.DataFrame] = []
    for payload in payloads:
        standings = extractor.parse_standings(payload.raw, payload.season_label)
        matches = extractor.parse_matches(payload.raw, payload.season_label)
        if not standings.empty:
            standings_frames.append(standings)
        if not matches.empty:
            matches_frames.append(matches)

    standings_df = pd.concat(standings_frames, ignore_index=True) if standings_frames else pd.DataFrame()
    matches_df = pd.concat(matches_frames, ignore_index=True) if matches_frames else pd.DataFrame()

    if not matches_df.empty:
        matches_df = matches_df.drop_duplicates(subset=["match_url", "kickoff"], keep="first")

    standings_path = OUTDIR / "standings.csv"
    matches_path = OUTDIR / "matches.csv"
    if not standings_df.empty:
        standings_df.to_csv(standings_path, index=False)
    if not matches_df.empty:
        matches_df.to_csv(matches_path, index=False)

    feature_builder = FeatureBuilder(standings_df, matches_df)
    features_df = feature_builder.build_feature_frame()
    features_sample_path = OUTDIR / "features_sample.csv"
    if not features_df.empty:
        features_df.head(10).to_csv(features_sample_path, index=False)

    trainer = ModelTrainer(features_df)
    report, calibrated_model = trainer.train()
    model_report_path = OUTDIR / "model_report.json"
    model_report_path.write_text(report.to_json(), encoding="utf-8")

    upcoming_df = feature_builder.build_upcoming_features()
    predictions_df = pd.DataFrame()
    if calibrated_model is not None:
        predictions_df = trainer.predict_upcoming(upcoming_df, calibrated_model)
    predictions_path = OUTDIR / "predictions_upcoming.csv"
    if not predictions_df.empty:
        predictions_df.sort_values(by="kickoff", inplace=True, ignore_index=True)
        predictions_df.head(30).to_csv(predictions_path, index=False)

    print(f"Authentication source: {auth_source}")
    print(f"Standings rows: {len(standings_df)}")
    if not standings_df.empty:
        print(standings_df.head(5))
    else:
        print("Standings dataframe is empty.")

    print(f"Matches rows: {len(matches_df)}")
    if not matches_df.empty:
        print(matches_df.head(5))
    else:
        print("Matches dataframe is empty.")

    if not predictions_df.empty:
        print("Predictions (top 5):")
        print(predictions_df.head(5))
    else:
        print("No predictions generated. Upcoming feature frame was empty.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ExpectedScore Premier League pipeline")
    parser.add_argument("--username", help="ExpectedScore username", default=os.getenv("EXPECTED_SCORE_USERNAME"))
    parser.add_argument("--password", help="ExpectedScore password", default=os.getenv("EXPECTED_SCORE_PASSWORD"))
    parser.add_argument(
        "--cookies",
        help="Path to Netscape cookies.txt for reuse/refreshed authentication",
        default=os.getenv("EXPECTED_SCORE_COOKIES", str(DEFAULT_COOKIES_PATH)),
    )
    parser.add_argument(
        "--session-cookie",
        help="Raw PHPSESSID value for quick session reuse",
        default=os.getenv("EXPECTED_SCORE_SESSION_COOKIE"),
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    cookies_path = Path(args.cookies).expanduser() if args.cookies else None
    try:
        run_pipeline(args.username, args.password, cookies_path, args.session_cookie)
    except LoginError as exc:
        LOGGER.error(str(exc))
        LOGGER.error("Authentication failed. Provide valid credentials or a usable cookies.txt file.")
        sys.exit(1)
    except Exception as exc:  # pragma: no cover - top level safeguard
        LOGGER.exception("Pipeline execution failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
