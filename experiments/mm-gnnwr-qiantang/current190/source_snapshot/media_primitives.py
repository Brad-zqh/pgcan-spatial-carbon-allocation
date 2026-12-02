"""Pinned read-only media assembly functions; dependencies injected by preparation."""

def media_features(index):
    located = pd.read_csv(SOURCES["locations"], dtype={"work_id": str}, keep_default_na=False)
    ledger = pd.read_csv(SOURCES["ledger"], dtype={"work_id": str}, keep_default_na=False)
    eligible = located.loc[
        located.published_at.str.startswith("2025")
        & located.kind.isin(["photo","video"])
        & located.site_ids.ne("") & ~located.site_ids.str.contains("|", regex=False)
        & located.facility_anchor_grids.ne("")
    ].drop_duplicates("sha256")
    counts = pd.DataFrame(0., index=index, columns=sorted(eligible.platform.unique()))
    footprint = {}
    for row in eligible.itertuples():
        value = row.scene_grid_candidates if row.site_ids == "port" and row.scene_grid_candidates else row.facility_anchor_grids
        cells = value.split("|")
        if not set(cells) <= set(index):
            raise ValueError("Unknown grid in geolocation ledger")
        footprint.setdefault(row.site_ids, set()).update(cells)
        counts.loc[cells,row.platform] += 1/len(cells)

    flags = pd.DataFrame(False,index=index,columns=["text","photos","video"])
    archive = located.merge(ledger[["platform","work_id","site","grid_ids","text_used"]],
                            on=["platform","work_id"],validate="m:1")
    archive = archive.loc[
        archive.location_role.isin(["scene","port_area"])
        & archive.published_at.str.startswith("2025")
        & archive.kind.isin(["photo","video"])
    ].sort_values(["platform","work_id","file"]).drop_duplicates("sha256")
    if len(archive) != ledger.files.sum():
        raise ValueError("Archived social-media selection does not match the source ledger")
    for row in archive.itertuples():
        cells = row.grid_ids.split("|")
        flags.loc[cells,"photos" if row.kind=="photo" else "video"] = True
        if row.text_used:
            flags.loc[cells,"text"] = True
        footprint.setdefault(row.site,set()).update(cells)
    raw_text = pd.read_csv(SOURCES["text"]).set_index("grid_id").loc[index].filter(regex="^text_")
    visual = pd.read_csv(SOURCES["visual"]).set_index("grid_id").loc[index]
    cov = np.column_stack((np.log1p(counts.to_numpy()), flags.to_numpy(dtype=float)))
    features = {"text":raw_text.to_numpy(), "photos":visual.filter(regex="^photo_").to_numpy(),
                "video":visual.filter(regex="^video_").to_numpy()}
    available = {col:flags[col].to_numpy() for col in flags}
    for name, values in features.items():
        if np.any(values[~available[name]]):
            raise ValueError(f"Archive has {name} outside its verified support")
    broad = np.any(cov != 0,axis=1)
    positions = {name:index.get_indexer(sorted(cells)) for name,cells in footprint.items()}
    scale = lambda rows: rows.groupby("platform").agg(
        works=("work_id","nunique"), files=("sha256","size")).to_dict(orient="index")
    inventory = dict(facility_linked=scale(eligible), archived=scale(archive),
                     broad_grids=int(broad.sum()), facilities=len(positions),
                     feature_support={name:int(values.sum()) for name,values in available.items()})
    return cov, features, available, positions, broad, inventory

def load_media(index):
    """Keep the verified feature bank and add audited scene types by medium."""
    coverage, content, available, sites, _, inventory = media_features(index)
    review = pd.read_csv(REVIEW, keep_default_na=False, dtype={'work_id':str})
    admitted = review.loc[review.model_scene.isin(CUES)]
    loc = pd.read_csv(SOURCES['locations'], keep_default_na=False, dtype={'work_id':str}).drop_duplicates('sha256').set_index('sha256')
    if not admitted.sha256.is_unique or not admitted.sha256.isin(loc.index).all():
        raise ValueError('Unknown reviewed scene')
    reference = loc.loc[admitted.sha256]
    for col, expected in [('site',reference.site_ids),('kind',reference.kind),('work_id',reference.work_id)]:
        if not np.array_equal(admitted[col].to_numpy(), expected.to_numpy()):
            raise ValueError('Media identity mismatch')
    for arm, kind in [('photos','photo'),('video','video')]:
        rows = admitted[admitted.kind==kind]
        scene = np.zeros((len(index),len(CUES)))
        for site, cue in rows[['site','model_scene']].drop_duplicates().itertuples(index=False,name=None):
            scene[sites[site], CUES.index(cue)] = 1
        content[arm] = np.column_stack((content[arm],scene))
        available[arm] = available[arm] | scene.any(1)
    coverage = np.column_stack((coverage, *[available[k] for k in BASIC]))
    inventory['final_grid_support'] = {k:int(available[k].sum()) for k in BASIC}
    inventory['final_facility_support'] = {k:sum(bool(available[k][ix].any()) for ix in sites.values()) for k in BASIC}
    inventory['reviewed_works_by_kind'] = admitted[['kind','platform','work_id']].drop_duplicates().groupby('kind').size().to_dict()
    inventory['reviewed_files_by_kind'] = admitted.groupby('kind').size().to_dict()
    return coverage, content, available, sites, inventory
