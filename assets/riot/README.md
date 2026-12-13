# Riot display assets

Official Riot Games Data Dragon assets are cached under their version directory. The current viewer uses `16.22.1`, matching the reviewed API patch family. `manifest.json` records each source URL and SHA-256 checksum. Downloaded assets are Riot Games intellectual property; this project is not endorsed by Riot Games.

Sources: [Data Dragon documentation](https://developer.riotgames.com/docs/lol#data-dragon), public CDN `https://ddragon.leagueoflegends.com/cdn/16.22.1/`.

The minimap is a reference image, not a reconstruction of elemental terrain or live vision. Its alignment to timeline coordinates uses an approximate 0–15000 extent. Champion positions are recorded snapshots; objective-event overlays stop strictly before the prediction timestamp. Pit landmarks show locations, not whether a monster is alive. Missing icons fall back to team-colored markers.

Refresh/recreate assets with the project interpreter: `python -m dragon_control.assets`. Downloading these public files does not use a Riot API key. Keep asset attribution and the manifest if sharing the app.
# League client fonts

`fonts/` contains unmodified Beaufort for LOL (regular/bold) and Spiegel (regular/semibold/bold) client fonts, retrieved from CommunityDragon's mirror of Riot's client assets. Source URLs, file sizes and SHA-256 hashes are recorded in `fonts/manifest.json`. League's official website uses Beaufort for LOL for display headings and Spiegel for body text: https://www.leagueoflegends.com/en-us/league-of-legends-downloads/ .

These remain Riot/third-party proprietary assets, not project-authored or open-source fonts. Windows loads them privately for the viewer process; the app does not install fonts or require network access at startup. Missing fonts fall back to the platform font. Chart typography changes are scoped to viewer figures, not research outputs.

