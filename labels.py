"""GLiNER Labels Rulebook - Entity extraction categories for misinformation tracking"""

MISINFORMATION_LABELS = [
    "person",        # public figures and individuals
    "organization",  # institutions and groups
    "disease",       # health conditions
    "technology",    # technologies and products
    "chemical",      # substances, compounds
    "statistic",     # percentages, numbers, death counts
    "event",         # elections, wars, protests
    "location",      # countries, cities, regions
    "platform",      # Twitter, WhatsApp, Facebook
    "date",          # specific dates, timeframes
    "media_outlet",  # CNN, Fox News, BBC
    "website"        # specific URLs or site names
]

# Label descriptions for context
LABEL_DESCRIPTIONS = {
    "person": "Individuals - politicians, celebrities, scientists, public figures",
    "organization": "Entities - companies, governments, NGOs, institutions",
    "disease": "Health conditions - viruses, diseases, syndromes",
    "technology": "Tech innovations - 5G, vaccines, microchips, AI systems",
    "chemical": "Substances - drugs, toxins, elements, compounds",
    "statistic": "Numbers - percentages, death counts, infection rates",
    "event": "Major occurrences - elections, wars, protests, disasters",
    "location": "Geographical areas - countries, cities, regions, landmarks",
    "platform": "Social media - Twitter, WhatsApp, Facebook, TikTok",
    "date": "Temporal references - dates, years, timeframes",
    "media_outlet": "News organizations - CNN, Reuters, BBC, Fox News",
    "website": "URLs and website names - snopes.com, specific domains"
}
