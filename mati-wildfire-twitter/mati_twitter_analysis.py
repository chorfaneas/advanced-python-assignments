# -*- coding: utf-8 -*-
# %% Cell 0: Import Libraries || function || read csv

import pandas as pd
import matplotlib.pyplot as plt
import string
import seaborn as sns
import numpy as np
from matplotlib.colors import LogNorm
import re
import os


os.makedirs('plots', exist_ok=True)

# =============================================================================
#                        Functions Definition:
# =============================================================================

STRONG_TERMS = r"""
\bματι\b|\bματιου\b|
ραφηνα|βουτζα|κοκκινο\ λιμανακι|αργυρα\ ακτη|νεα\ μακρη|νεασ\ μακρησ|
μαραθων|ζουμπερι|ντραφι|κινετα|νταου|πεντελη|πικερμι|λυρειο|
πυρκαγι|φωτια|φωτιε|φλογε|πυρινο|αναζωπυρωση|μετωπο\ τησ\ φωτιασ|
απανθρακωμεν|αποτεφρωμεν|αποτεφρωθηκ|καμ+εν|σταχτη|
πυροσβεστ|πυροσβεση|καναντερ|ελικοπτερ|εναερια\ μεσα|εκκενω|εκκενωθ|
\#mati|\#matiattikis|\#rafina|\#kineta|\#pyrkagia|\#greecefires|
\#greecewildfires|\#prayforgreece|
mati\ attikis|neos\ voutzas|greece\ fire|greek\ wildfire
"""


IMPACT_TERMS = r"""
νεκρ|θυματ|θανοντ|σορου|σορων|agnooumen|εγκαυματ|εγκαυμ|διασωθεντ|
τραγωδια|ολοκαυτωμα|θρηνο|κηδει|πυροπληκτ|αποζημιωσ|
\b10[0-9]\b|\b112\b|\b199\b
"""


RELIEF_TERMS = r"""
ερυθροσ\ σταυροσ|ειδη\ πρωτησ\ αναγκησ|ανθρωπιστικ|εθελοντ|αιμοδοσια|
συγκεντρωση\ ειδων|στηριξη\ πληγεντ|πληγεντ|αρωγη|ανακουφιση|
καταφυγιο|φιλοξενια|δωρεα
"""

LEGAL_TERMS = r"""
ευθυν|συγκαλυψ|κουκουλωμα|παραιτηση|ενοχ|αθωωθηκ|αθωωση|
δικογραφια|κατηγορητηριο|ανακριτ|εισαγγελ|εφετειο|πλημμελειοδικειο|
ανθρωποκτονια|εξ\ αμελειασ|παραγραφη|δολιοφθορα
"""


POLITICAL_TERMS = r"""
τοσκα|δουρου|ψινακη|ρακιντζη|καπακη|χαρδαλια|σκουρλετη|καμμενο|
τσιπρα|μητσοτακη|τζανακοπουλο|σπιρτζη|συνολακη|χρυσοχοιδη|
\bσυριζα\b|\bνδ\b|νεα\ δημοκρατια|κυβερνηση|κυβερνητικ|αντιπολιτευση|
πρωθυπουργ|υπουργ|πολιτικη\ προστασια|\bγγππ\b|πολιτικ|
@atsipras|@kmitsotakis|@primeministergr|@neademokratia|@syriza_gr|
primeminister|tsipras|mitsotakis
"""


HARD_EXCLUDE = r"""
j2us|goutsou|koklo|κοκλων|survivor|gntm|nomad|masterchef|the\ voice
"""


SOFT_EXCLUDE = r"""
ματια\ μου|ματια\ σου|ματια\ τησ|ματια\ του|ματακι|ματιασμα|κακο\ ματι|
ματι\ του\ κυκλωνα|κλεισε\ το\ ματι|με\ το\ ματι|ματι\ γατασ|
πηρε\ φωτια\ το\ twitter|παιζει\ με\ τη\ φωτια|
βαζω\ το\ χερι\ μου\ στη\ φωτια|φωτια\ στα\ ζευγαρια
"""


def _compile(pattern):
    return re.compile(re.sub(r"\s*\n\s*", "", pattern.strip()), re.UNICODE)


def normalize_series(s):
    out = s.fillna("").str.lower()
    out = out.str.normalize("NFD").str.replace(
        r"[\u0300-\u036f]", "", regex=True)
    out = out.str.replace("ς", "σ", regex=False)
    out = out.str.replace(r"[^\w\s#@]", " ", regex=True)
    return out.str.replace(r"\s+", " ", regex=True).str.strip()


def score_relevance(df, text_col="text", threshold=3, weights=None):
    if weights is None:
        weights = {"strong": 3, "impact": 3,
                   "relief": 2, "legal": 2, "political": 1}

    norm = normalize_series(df[text_col])
    raw_lower = df[text_col].fillna("").str.lower()

    out = df.copy()
    out["hit_strong"] = norm.str.contains(_compile(STRONG_TERMS), na=False)
    out["hit_impact"] = norm.str.contains(_compile(IMPACT_TERMS), na=False)
    out["hit_relief"] = norm.str.contains(_compile(RELIEF_TERMS), na=False)
    out["hit_legal"] = norm.str.contains(_compile(LEGAL_TERMS), na=False)
    out["hit_political"] = norm.str.contains(
        _compile(POLITICAL_TERMS), na=False)

    out["hit_legal"] |= raw_lower.str.contains(
        r"\bδίκη[νς]?\b", regex=True, na=False)

    out["relevance_score"] = (
        weights["strong"] * out["hit_strong"].astype(int) +
        weights["impact"] * out["hit_impact"].astype(int) +
        weights["relief"] * out["hit_relief"].astype(int) +
        weights["legal"] * out["hit_legal"].astype(int) +
        weights["political"] * out["hit_political"].astype(int)
    )

    hard = norm.str.contains(_compile(HARD_EXCLUDE), na=False)
    soft = norm.str.contains(_compile(SOFT_EXCLUDE), na=False)
    out.loc[hard | (soft & ~out["hit_strong"]), "relevance_score"] = 0

    out["is_relevant"] = out["relevance_score"] >= threshold
    return out


def filter_report(scored, threshold, n_samples=5, seed=42):
    """Print filtering statistics and stratified samples for manual inspection."""
    kept, dropped = scored["is_relevant"].sum(), (~scored["is_relevant"]).sum()
    print(f"Total tweets            : {len(scored)}")
    print(f"Relevant (kept)         : {kept} ({kept/len(scored)*100:.1f}%)")
    print(
        f"Irrelevant (discarded)  : {dropped} ({dropped/len(scored)*100:.1f}%)")

    print("\n--- Score distribution ---")
    print(scored["relevance_score"].value_counts().sort_index().to_string())

    print("\n--- Tier hit rates ---")
    for tier in ["strong", "impact", "relief", "legal", "political"]:
        rate = scored[f"hit_{tier}"].mean() * 100
        print(f"  {tier:<10}: {rate:5.1f}%")

    for label, subset in [
        ("KEPT (at threshold)",
         scored[scored["relevance_score"] == threshold]),
        ("KEPT (high score)",
         scored[scored["relevance_score"] >= threshold + 3]),
        ("DISCARDED (near miss)", scored[(scored["relevance_score"] > 0) &
                                         (scored["relevance_score"] < threshold)]),
        ("DISCARDED (zero)",     scored[scored["relevance_score"] == 0]),
    ]:
        print(f"\n{'='*70}\n--- SAMPLE: {label} (n={len(subset)}) ---")
        if subset.empty:
            print("  (empty)")
            continue
        k = min(n_samples, len(subset))
        for i, txt in enumerate(subset["text"].sample(k, random_state=seed)):
            print(f"{i+1}. {str(txt)[:200]}\n")
    return


def plot_bursts(dates, volume, rolling_mean, burst_days, burst_volume, window_size=7):
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(dates, volume, label='Daily Tweet Volume',
            color='dodgerblue', alpha=0.8)
    ax.plot(dates, rolling_mean,
            label=f'{window_size}-Day Rolling Average', color='darkorange', linewidth=2)
    ax.scatter(burst_days, burst_volume,
               color='red', label='Burst Detected', zorder=5, s=50)

    ax.set_title(
        'Temporal Burst Detection in Twitter Activity (Mati Wildfire)', fontsize=16, pad=15)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Number of Tweets', fontsize=12)
    ax.legend(fontsize=11)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join('plots', 'temporal_burst_detection.png'))
    plt.show()

    return


def Author_Activity_Plot(authors):
    top_authors = authors.head(15)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(
        [f"{x}" for x in top_authors['author_id']],
        top_authors['tweet_count'], color='Crimson', alpha=0.8)

    ax.set_title('Top 15 Most Active Authors by Tweet Volume',
                 fontsize=14, pad=15)
    ax.set_xlabel('Total Tweets', fontsize=12)
    ax.set_ylabel('Author ID', fontsize=12)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join('plots', 'top_active_authors.png'))
    plt.show()

    return


def minmax(s):
    s = pd.to_numeric(s, errors='coerce')
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng else s * 0


def Average_Tweet_by_Hour_plot(hourly_volume_df):
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(hourly_volume_df['hour'], hourly_volume_df['avg_tweets'],
           color='teal', edgecolor='black', alpha=0.8)
    ax.set_title('Average Tweet Volume by Hour of the Day',
                 fontsize=15, pad=15)
    ax.set_xlabel('Hour of the Day (0-23)', fontsize=12)
    ax.set_ylabel('Average Number of Tweets', fontsize=12)
    ax.set_xticks(range(0, 24))

    plt.tight_layout()
    plt.savefig(os.path.join('plots', 'average_tweet_by_hour.png'))
    plt.show()

    return


def Engagement_Plot(df):
    top = df.head(15)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(top['author_id'].astype(str), top['original_engagement_rate'],
            color='seagreen', alpha=0.85)
    ax.set_title('Top 15 Authors by Average Engagement Rate',
                 fontsize=14, pad=15)
    ax.set_xlabel('Engagement per Tweet (likes + RTs + replies)', fontsize=12)
    ax.set_ylabel('Author ID', fontsize=12)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join('plots', 'top_engaged_authors.png'))
    plt.show()
    return


def Weekly_Heatmap_Plot(relevant_tweets, top_n_weeks=None):
    data = relevant_tweets.pivot_table(
        index='year_week', columns='day_name',
        values='tweet_id', aggfunc='count', fill_value=0
    )
    ordered_days = ['Monday', 'Tuesday', 'Wednesday',
                    'Thursday', 'Friday', 'Saturday', 'Sunday']
    data = data.reindex(columns=ordered_days, fill_value=0).sort_index()

    if top_n_weeks:
        data = data.loc[data.sum(axis=1).nlargest(
            top_n_weeks).index].sort_index()

    fig, ax = plt.subplots(figsize=(10, max(6, len(data) * 0.22)))
    sns.heatmap(data, cmap='YlOrRd', linewidths=.3, ax=ax,
                norm=LogNorm(vmin=1, vmax=max(data.values.max(), 2)),
                cbar_kws={'label': 'Tweet volume (log scale)'})
    ax.set_title('Weekly Tweet Volume Heatmap (Mati Wildfire)',
                 fontsize=16, pad=15)
    ax.set_xlabel('Day of the Week', fontsize=12)
    ax.set_ylabel('ISO Year-Week', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join('plots', 'weekly_tweet_volume_heatmap.png'))
    plt.show()
    return


def Retweet_Dependency_Plot(retweet_analysis):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(retweet_analysis['retweet_percentage'], bins=20,
            color='purple', alpha=0.7, edgecolor='black')
    ax.set_title(
        'Distribution of Retweet Dependency Across Authors', fontsize=15, pad=15)
    ax.set_xlabel('Percentage of Retweets (%)', fontsize=12)
    ax.set_ylabel('Number of Authors', fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join('plots', 'retweet_dependency_distribution.png'))
    plt.show()
    return


def Catalyst_Influence_Plot(final_suspects):
    fig, ax = plt.subplots(figsize=(12, 7))
    scatter = ax.scatter(
        final_suspects['avg_lag_time'],
        final_suspects['avg_contribution'],
        # Scale factor for bubble visualization
        s=final_suspects['bursts_triggered'] * 50,
        c=final_suspects['retweet_percentage'],
        cmap='coolwarm',
        alpha=0.8,
        edgecolors='black'
    )

    ax.set_title(
        'Catalyst Authors: Pre-Burst Activity vs Contribution', fontsize=15, pad=15)
    ax.set_xlabel('Average Lag Time (Minutes before Burst Onset)', fontsize=12)
    ax.set_ylabel('Average Contribution to Burst Volume (%)', fontsize=12)

    cbar = plt.colorbar(scatter)
    cbar.set_label('Retweet Percentage (%)', rotation=270, labelpad=15)

    plt.tight_layout()
    plt.savefig(os.path.join('plots', 'catalyst_authors_influence.png'))
    plt.show()
    return
# =============================================================================


filename = r'data/mati.csv'

column_names = ["author_id", "created_at", "geo", "tweet_id", "lang",
                "like_count", "quote_count", "reply_count", "retweet_count",
                "source", "text"]

tweets_df = pd.read_csv(filename, names=column_names, header=None)
tweets_df["timestamps"] = pd.to_datetime(
    tweets_df['created_at'], errors='coerce', utc=True)
tweets_df = tweets_df.dropna(subset=['timestamps']).copy()
tweets_df["timestamps"] = tweets_df["timestamps"].dt.tz_convert(
    'Europe/Athens')
tweets_df["dates"] = tweets_df["timestamps"].dt.date
tweets_df['is_retweet'] = tweets_df['text'].str.match(r'^\s*RT\s+@', na=False)

# %% Cell 1. Filtering Irrelevant Tweets

RELEVANCE_THRESHOLD = 3

scored_df = score_relevance(tweets_df, text_col="text",
                            threshold=RELEVANCE_THRESHOLD)

relevant_tweets = scored_df[scored_df["is_relevant"]].copy()
irrelevant_tweets = scored_df[~scored_df["is_relevant"]].copy()

filter_report(scored_df, RELEVANCE_THRESHOLD)


print("\n--- Threshold sensitivity ---")
for t in [2, 3, 4, 5]:
    n = (scored_df["relevance_score"] >= t).sum()
    print(f"  threshold >= {t}: {n:>7} tweets ({n/len(scored_df)*100:5.1f}%)")


# %% Cell 2. Temporal Burst Detection with Moving Averages

daily_volume_df = relevant_tweets.groupby(
    'dates').size().reset_index(name='volume')
daily_volume_df['dates'] = pd.to_datetime(daily_volume_df['dates'])
daily_volume_df = daily_volume_df.set_index('dates').asfreq('D', fill_value=0)
daily_volume_df = daily_volume_df.reset_index()

window_size = 7
past = daily_volume_df['volume'].shift(
    1).rolling(window=window_size, min_periods=3)
daily_volume_df['rolling_mean'] = past.mean()
daily_volume_df['rolling_std'] = past.std()
daily_volume_df['burst_threshold'] = daily_volume_df['rolling_mean'] + \
    2 * daily_volume_df['rolling_std']
daily_volume_df['is_burst'] = daily_volume_df['volume'] > daily_volume_df['burst_threshold']

burst_days = daily_volume_df[daily_volume_df['is_burst']]
print(f"Found {len(burst_days)} days with bursts of activity.")
print(burst_days[['dates', 'volume', 'rolling_mean',
      'burst_threshold']].head(10).to_string())

plot_bursts(daily_volume_df['dates'], daily_volume_df['volume'],
            daily_volume_df['rolling_mean'], burst_days['dates'], burst_days['volume'], window_size)

# %% Cell 3. Author Activity Ranking

author_activity_df = (
    relevant_tweets.groupby('author_id')
    .agg(
        tweet_count=('tweet_id', 'count'),
        first_tweet=('timestamps', 'min'),
        last_tweet=('timestamps', 'max')
    )
    .reset_index()
)

author_activity_df['time_span_days'] = (author_activity_df['last_tweet'] - author_activity_df['first_tweet']
                                        ).dt.total_seconds()/86400

author_activity_df['avg_interval_minutes'] = author_activity_df.apply(
    lambda row: (row['time_span_days'] * 24 * 60) / (row['tweet_count'] - 1)
    if row['tweet_count'] > 1 else pd.NA,
    axis=1
)

norm_count = minmax(author_activity_df['tweet_count'])
norm_span = minmax(author_activity_df['time_span_days'])
norm_interval = 1 - minmax(author_activity_df['avg_interval_minutes'])
norm_interval = norm_interval.fillna(0)

author_activity_df['activity_score'] = (
    0.5 * norm_count +
    0.3 * norm_span +
    0.2 * norm_interval
)

author_activity_df = author_activity_df.sort_values(
    by='activity_score', ascending=False).reset_index(drop=True)
print(
    f"Total unique authors in the relevant dataset: {len(author_activity_df)}")
print("\n--- Top 5 Most Active Authors ---")
print(author_activity_df[['author_id', 'tweet_count',
      'time_span_days', 'activity_score']].head(5).to_string())

Author_Activity_Plot(author_activity_df)

# %% Cell 4. Time-of-Day Analysis

relevant_tweets['hour'] = relevant_tweets['timestamps'].dt.hour
total_days = len(daily_volume_df)
hourly_volume_df = (
    relevant_tweets.groupby('hour')
    .size()
    .reindex(range(24), fill_value=0)
    .reset_index(name='total_tweets')
)
hourly_volume_df['avg_tweets'] = hourly_volume_df['total_tweets'] / total_days
print("--- Average Activity per Hour (Sample) ---")
print(hourly_volume_df.head(5).to_string())

Average_Tweet_by_Hour_plot(hourly_volume_df)

# %% Cell 5. Engagement Metrics Aggregation


engagement_df = (
    relevant_tweets.groupby('author_id')
    .agg(
        total_tweets=('tweet_id', 'count'),
        original_tweets=('is_retweet', lambda s: (~s).sum()),
        total_likes=('like_count', 'sum'),
        total_retweets=('retweet_count', 'sum'),
        total_replies=('reply_count', 'sum')
    )
    .reset_index()
)

engagement_df['total_engagement'] = (
    engagement_df['total_likes'] +
    engagement_df['total_retweets'] +
    engagement_df['total_replies']
)

orig = relevant_tweets[~relevant_tweets['is_retweet']]
orig_eng = (
    orig.groupby('author_id')
        .apply(lambda g: (g['like_count'] + g['retweet_count'] + g['reply_count']).sum() / len(g))
        .rename('original_engagement_rate')
)
engagement_df = engagement_df.merge(orig_eng, on='author_id', how='left')

meaningful_engagement_df = engagement_df[engagement_df['total_tweets'] >= 5].copy(
)
top_engaged_authors = meaningful_engagement_df.sort_values(
    by='original_engagement_rate', ascending=False).reset_index(drop=True)

print("--- Top 10 Authors with the Highest Engagement Rate (Minimum: 5 Tweets) ---")
print(top_engaged_authors.head(10).to_string())

Engagement_Plot(top_engaged_authors)

# %% Cell 6. Time-Gap Analysis Between Tweets

gaps = relevant_tweets.sort_values(by=['author_id', 'timestamps']).copy()
gaps['time_gap_seconds'] = gaps.groupby(
    'author_id')['timestamps'].diff().dt.total_seconds()
gaps['short_gap'] = gaps['time_gap_seconds'] < 60
gaps['long_gap'] = gaps['time_gap_seconds'] > 86400


time_gap_df = (
    gaps.dropna(subset=['time_gap_seconds'])
    .groupby('author_id')
    .agg(
        avg_gap_seconds=('time_gap_seconds', 'mean'),
        std_gap_seconds=('time_gap_seconds', 'std'),
        short_gaps_count=('short_gap', 'sum'),
        long_gaps_count=('long_gap', 'sum'),
        total_gaps=('time_gap_seconds', 'count')
    )
    .reset_index()
)

time_gap_df = time_gap_df[time_gap_df['total_gaps'] >= 3].copy()

time_gap_df['short_gap_ratio'] = (
    time_gap_df['short_gaps_count'] / time_gap_df['total_gaps']
)
time_gap_df['long_gap_ratio'] = (
    time_gap_df['long_gaps_count'] / time_gap_df['total_gaps']
)

time_gap_df['gap_cv'] = (
    time_gap_df['std_gap_seconds'] / time_gap_df['avg_gap_seconds']
)

burstiness_authors = time_gap_df.sort_values(
    by='short_gap_ratio', ascending=False).reset_index(drop=True)

print("--- Top 10 Accounts by Proportion of Sub-Minute Gaps ---")
print(burstiness_authors[['author_id', 'total_gaps', 'short_gap_ratio',
                          'long_gap_ratio', 'avg_gap_seconds',
                          'gap_cv']].head(10).to_string())
# %% Cell 7. Weekly Activity Patterns

iso = relevant_tweets['timestamps'].dt.isocalendar()
relevant_tweets['iso_year'] = iso['year'].astype(int)
relevant_tweets['iso_week'] = iso['week'].astype(int)
relevant_tweets['year_week'] = (
    relevant_tweets['iso_year'].astype(str) + '-W' +
    relevant_tweets['iso_week'].astype(str).str.zfill(2)
)
relevant_tweets['day_of_week_num'] = relevant_tweets['timestamps'].dt.dayofweek
day_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday',
             4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
relevant_tweets['day_name'] = relevant_tweets['day_of_week_num'].map(day_names)

print(f"Weeks covered: {relevant_tweets['year_week'].nunique()}")
Weekly_Heatmap_Plot(relevant_tweets)

# %% Cell 8. Author Retweet Dependency

retweet_analysis = relevant_tweets.groupby('author_id').agg(
    total_tweets=('tweet_id', 'count'),
    total_retweets=('is_retweet', 'sum')
).reset_index()

retweet_analysis['original_tweets'] = (
    retweet_analysis['total_tweets'] - retweet_analysis['total_retweets'])
retweet_analysis['retweet_percentage'] = (
    retweet_analysis['total_retweets'] / retweet_analysis['total_tweets']) * 100

retweet_analysis['retweet_to_original_ratio'] = np.where(
    retweet_analysis['original_tweets'] > 0,
    retweet_analysis['total_retweets'] / retweet_analysis['original_tweets'],
    np.inf
)

MIN_TWEETS = 10
significant = retweet_analysis[retweet_analysis['total_tweets']
                               >= MIN_TWEETS].copy()
significant = significant.sort_values(by='retweet_percentage',
                                      ascending=False).reset_index(drop=True)

print(f"--- Top 10 Retweet-Dependent Accounts (min {MIN_TWEETS} tweets) ---")
print(significant.head(10).to_string())
print(f"\nAuthors analysed: {len(significant)} / {len(retweet_analysis)}")

Retweet_Dependency_Plot(significant)

# %% Cell 9. Burst-Origin Analysis

burst_origins = []
TZ = 'Europe/Athens'
WINDOW_HOURS = 6


for burst_date in burst_days['dates']:
    burst_onset = pd.Timestamp(burst_date).tz_localize(TZ)
    window_start = burst_onset - pd.Timedelta(hours=WINDOW_HOURS)
    burst_end = burst_onset + pd.Timedelta(days=1)

    mask = (relevant_tweets['timestamps'] >= window_start) & (
        relevant_tweets['timestamps'] < burst_end)
    burst_data = relevant_tweets[mask].copy()

    if burst_data.empty:
        continue

    burst_data['is_in_window'] = burst_data['timestamps'] < burst_onset

    author_burst = burst_data.groupby('author_id').agg(
        tweets_in_window=('is_in_window', 'sum'),
        total_burst_tweets=('tweet_id', 'count'),
        first_tweet_time=('timestamps', 'min')
    ).reset_index()

    catalysts = author_burst[author_burst['tweets_in_window'] > 0].copy()
    total_tweets_in_this_burst = len(burst_data[~burst_data['is_in_window']])
    catalysts['contribution_pct'] = np.where(
        total_tweets_in_this_burst > 0,
        (catalysts['total_burst_tweets'] - catalysts['tweets_in_window']
         ) / total_tweets_in_this_burst * 100,
        0
    )

    catalysts['lag_time_minutes'] = (
        (burst_onset - catalysts['first_tweet_time']).dt.total_seconds() / 60
    )
    catalysts['burst_date'] = burst_date
    burst_origins.append(catalysts)

all_catalysts = (pd.concat(burst_origins, ignore_index=True)
                 if burst_origins else pd.DataFrame())

print(f"Bursts analysed: {burst_days['dates'].nunique()}")
print(f"Total 'catalyst' instances detected: {len(all_catalysts)}")
if not all_catalysts.empty:
    print(all_catalysts.sort_values('contribution_pct', ascending=False)
          .head(10).to_string())


# %% Cell 10. Identification of Potentially Influential or Manipulative Authors

if all_catalysts.empty:
    print("No catalyst data available — skipping Task 10.")
else:
    consistent_catalysts = all_catalysts.groupby('author_id').agg(
        bursts_triggered=('burst_date', 'nunique'),
        avg_lag_time=('lag_time_minutes', 'mean'),
        avg_contribution=('contribution_pct', 'mean')   # Fix 5
    ).reset_index()

    MIN_BURSTS = 3
    top_influencers = consistent_catalysts[
        consistent_catalysts['bursts_triggered'] >= MIN_BURSTS
    ].copy()
    final_suspects = top_influencers.merge(
        retweet_analysis[['author_id', 'retweet_percentage']],
        on='author_id', how='left')
    final_suspects = final_suspects.merge(
        time_gap_df[['author_id', 'short_gaps_count', 'short_gap_ratio']],
        on='author_id', how='left')
    final_suspects = final_suspects.fillna(
        {'short_gaps_count': 0, 'short_gap_ratio': 0.0,
         'retweet_percentage': 0.0})
    final_suspects = final_suspects.sort_values(
        by='bursts_triggered', ascending=False)

    print("--- TOP 10 Accounts with Potential Influence or Coordinated Activity ---")
    print(final_suspects.head(10).to_string())

    Catalyst_Influence_Platform = Catalyst_Influence_Plot(final_suspects)
