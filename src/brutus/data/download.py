"""
Harvard Dataverse and Zenodo download utilities managed by Pooch.
"""

import pathlib

__all__ = [
    "fetch_isos",
    "fetch_tracks",
    "fetch_dustmaps",
    "fetch_grids",
    "fetch_offsets",
    "fetch_nns",
    "fetch_filters",
    "fetch_calibrations",
]

import pooch

# Mapping of data file names to their corresponding DOIs for citation and download
_dois = {
    "MIST_1.2_iso_vvcrit0.0.h5": "10.7910/DVN/FZMFQY/BKAG41",
    "MIST_1.2_iso_vvcrit0.4.h5": "10.7910/DVN/FZMFQY/PRGJIP",
    "MIST_1.2_EEPtrk.h5": "10.7910/DVN/JV866N/FJ5NNO",
    "bayestar2019_v1.h5": "10.7910/DVN/G49MEI/Y9UZPG",
    "grid_mist_v9.h5": "10.7910/DVN/7BA4ZG/Z7MGA7",
    "grid_mist_v8.h5": "10.7910/DVN/7BA4ZG/NKVZFT",
    "grid_bayestar_v5.h5": "10.7910/DVN/7BA4ZG/LLZP0B",
    "offsets_mist_v9.txt": "10.7910/DVN/L7D1FY/ASPSUR",
    "offsets_mist_v8.txt": "10.7910/DVN/L7D1FY/QTNKKN",
    "offsets_bs_v9.txt": "10.7910/DVN/L7D1FY/W4O6NJ",
    "nn_c3k.h5": "10.7910/DVN/MSCY2O/XHU1VJ",
}

# Provisional Zenodo hosting (DOI: 10.5281/zenodo.25234171; concept DOI:
# 10.5281/zenodo.25085424) for the new filter curves, SPHEREx LVF channels,
# spectral emulators, lightweight FastNN networks, MIST v1.2 (vvcrit0.4
# tracks), MIST v2.5, PARSEC v2.0 (0.10 Msun+) grids, and empirical
# calibrations. URLs/DOIs may later be aligned with Harvard Dataverse mirrors.
# Each file is fetched individually by Pooch so users download only what they
# request.
_ZENODO_RECORD = "25234171"
_ZENODO_BASE = f"https://zenodo.org/records/{_ZENODO_RECORD}/files"
_zenodo_urls = {
    f: f"{_ZENODO_BASE}/{f}?download=1"
    for f in (
        "filters_v1.h5",
        "nn_bosz2024.h5",
        "nn_marcs_bosz.h5",
        "nn_atlas9_bosz.h5",
        "nn_atlas9_ck03.h5",
        "nn_phoenix_newera.h5",
        "nn_tlusty_ob.h5",
        "nn_open_stitch.h5",
        "bosz2024_r2000.h5",
        "marcs_bosz_r2000.h5",
        "atlas9_bosz_r2000.h5",
        "atlas9_ck03_r2000.h5",
        "phoenix_newera_r2000.h5",
        "tlusty_ob_r2000.h5",
        "open_stitch_r2000.h5",
        "MIST_1.2_EEPtrk_vvcrit0.4.h5",
        "MIST_2.5_EEPtrk_vvcrit0.0.h5",
        "MIST_2.5_EEPtrk_vvcrit0.4.h5",
        "MIST_2.5_iso_vvcrit0.0.h5",
        "MIST_2.5_iso_vvcrit0.4.h5",
        "PARSEC_2.0_EEPtrk_rot0.00.h5",
        "PARSEC_2.0_EEPtrk_rot0.30.h5",
        "PARSEC_2.0_EEPtrk_rot0.60.h5",
        "PARSEC_2.0_EEPtrk_rot0.80.h5",
        "PARSEC_2.0_EEPtrk_rot0.90.h5",
        "PARSEC_2.0_EEPtrk_rot0.95.h5",
        "PARSEC_2.0_EEPtrk_rot0.99.h5",
        "PARSEC_2.0_iso_rot0.00.h5",
        "PARSEC_2.0_iso_rot0.30.h5",
        "PARSEC_2.0_iso_rot0.60.h5",
        "PARSEC_2.0_iso_rot0.80.h5",
        "PARSEC_2.0_iso_rot0.90.h5",
        "PARSEC_2.0_iso_rot0.95.h5",
        "PARSEC_2.0_iso_rot0.99.h5",
        "spherex_filters_v1.h5",
        "cal_mist_v2.5_open_stitch_r2000.h5",
        "corrections_mist_v2.5_open_stitch_r2000.h5",
        "corrections_mist_v2.5_open_stitch_r2000.txt",
        "offsets_mist_v2.5_open_stitch_r2000.txt",
        "cal_parsec_v2.0_open_stitch_r2000.h5",
        "corrections_parsec_v2.0_open_stitch_r2000.h5",
        "corrections_parsec_v2.0_open_stitch_r2000.txt",
        "offsets_parsec_v2.0_open_stitch_r2000.txt",
    )
}

# Create a Pooch data manager for robust file downloading and caching
strato = pooch.create(
    path=pooch.os_cache("astro-brutus"),  # Cache directory for downloaded files
    base_url="https://dataverse.harvard.edu/api/access/datafile/",  # Base URL for file downloads
    registry={
        # Mapping of file names to their SHA256 hashes for integrity checking
        "MIST_1.2_iso_vvcrit0.0.h5": "ac46048acb9c9c1c10f02ac1bd958a8c4dd80498923297907fd64c5f3d82cb57",
        "MIST_1.2_iso_vvcrit0.4.h5": "25d97db9760df5e4e3b65c686a04d5247cae5027c55683e892acb7d1a05c30f7",
        "MIST_1.2_EEPtrk.h5": "001558c1b32f4a85ea9acca3ad3f7332a565167da3f6164a565c3f3f05afc11b",
        "bayestar2019_v1.h5": "73064ab18f4d1d57b356f7bd8cbcc77be836f090f660cca6727da85ed973d1e6",
        "grid_mist_v9.h5": "7d128a5caded78ca9d1788a8e6551b4329aeed9ca74e7a265e531352ecb75288",
        "grid_mist_v8.h5": "b07d9c19e7ff5e475b1b061af6d1bb4ebd13e0e894fd0703160206964f1084e0",
        "grid_bayestar_v5.h5": "c5d195430393ebd6c8865a9352c8b0906b2c43ec56d3645bb9d5b80e6739fd0c",
        "offsets_mist_v9.txt": "e2c33ee4669ff4da67bcdd6e2d7551fbe4d4b3a6f95d29bb220da622304af468",
        "offsets_mist_v8.txt": "35425281b5d828431ca5ef93262cb7c6f406814b649d7e7ca4866b8203408e5f",
        "offsets_bs_v9.txt": "b5449c08eb7b894b6d9aa1449a351851ca800ef4ed461c987434a0c250cba386",
        "nn_c3k.h5": "bc86d4bf55b2173b97435d24337579a2f337e80ed050c73f1e31abcd04163259",
        # Filter curves and CALSPEC Vega spectrum
        "filters_v1.h5": "9e823d23d152c4b6c4e527020ff1a92f2e6dffe9b67f4d577fe58a228d52876a",
        "spherex_filters_v1.h5": "d73bf4fa1025080fd22007bc699d940c37214ac6385b50aa74170d4a9cdc3f52",
        # Empirical spectral, track, and photometric-offset calibrations (ab_vega_smooth)
        "cal_mist_v2.5_open_stitch_r2000.h5": "e5553babf98c510bfd0f17e4db3f71104c6ebbac301da750e3da3a99e9c1debd",
        "corrections_mist_v2.5_open_stitch_r2000.h5": "54e00d7a92a71b25a6b8ec9253f2ae4fa9976aad14b59be1dccefd4eb24eb01a",
        "corrections_mist_v2.5_open_stitch_r2000.txt": "4a1e528764d03a79b3f55acc89b440a863b2fba66b71f065d447836f09545a9e",
        "offsets_mist_v2.5_open_stitch_r2000.txt": "8d0ec9d65cc7f1c1fec88d4c2e20a77d463ce01de04f6a69b98fe0b5a9375155",
        "cal_parsec_v2.0_open_stitch_r2000.h5": "a23f47bc03905b95dc83e78f2767fdfa107ecf3368388c8e36f84a156bb62e0e",
        "corrections_parsec_v2.0_open_stitch_r2000.h5": "2bb079cfe4515f49a44c00d8586ba8e19251404c6e70774d7af68b14bbdbd2ea",
        "corrections_parsec_v2.0_open_stitch_r2000.txt": "b0b1691651127c67084baaefcf6ef8591eb449662c453b152cca020511af2ac3",
        "offsets_parsec_v2.0_open_stitch_r2000.txt": "4ca4f58ec6a1ea5c96f53b6474ba2e1b040e52f5336eb0f518c64b3be404f971",
        # Lightweight FastNN bolometric-correction networks (H=24, g23)
        "nn_bosz2024.h5": "632d8ee6f32298b64353f27c240aaee483f04431ffba317abc3ab1b277ef9e85",
        "nn_marcs_bosz.h5": "81640cfb397957af88b962f81b34e0c1d2ee5fcbc5777e88a1efcf98265c9629",
        "nn_atlas9_bosz.h5": "89941df6bfd9ba5d7d827a819aaa2a03911ee4d5c0626229bde1262e7347cea1",
        "nn_atlas9_ck03.h5": "67ae1bfaa3f85d8ee1b665314f4789495c089efb1ad516ade56863395a60f668",
        "nn_phoenix_newera.h5": "217f1e5ea0690b15ba7ba1b13f2cc9728ada0df0c63d9438d7dc7d1c585953b0",
        "nn_tlusty_ob.h5": "0164b95eeafd75536a2bac640ac0c91afd2e830ec2f36af62c96038671b0ddf9",
        "nn_open_stitch.h5": "3e0a1129986cdb86c5d3d226fd75c44c3202a00ce753a6a1dfcd820762b0471c",
        "nn_c3k_v1.3.h5": "1aeeb4532958f9f4c11223901f60d29dce83cdf91acb839a960405785d9edc5a",
        # Full R=2000 spectral SED emulators
        "bosz2024_r2000.h5": "e89507842db7d5ca8b395240b8989cc46a84e5e5e1c1f29135ac5eb0f2d108c9",
        "marcs_bosz_r2000.h5": "694519a43e4c3e51583aa21846e6aab72f35baad4a5d3f4cd8f9318257bbdeb8",
        "atlas9_bosz_r2000.h5": "c5d0ed863686f5117623bb809cd1af43d880162488a158fd3aa80f68e61261be",
        "atlas9_ck03_r2000.h5": "1e2aee7d0b29d68220fee21c3ecd4c20b1c8097c5bbd2fdcf8edad98389ef783",
        "phoenix_newera_r2000.h5": "99f290cf82f87e6127a9fc161ef5d9c1307a6c4b67494082cc1a533353311d7d",
        "tlusty_ob_r2000.h5": "94a3a8cf72d8518d3e4332f8b8e0b97e612ba79615abcace716eee6d4b301608",
        "open_stitch_r2000.h5": "b9e63c36bd4f7af8afb87aa15889fe535649c272ec47f68c94618f380c689543",
        "c3k_v1.3_r2000.h5": "ed4c01ca9f781e5ac852f7d996dd2dbc45888d3d16ca93ac60f03ec12f14e416",
        # MIST v1.2 rotating tracks and MIST v2.5 tracks & isochrones
        "MIST_1.2_EEPtrk_vvcrit0.4.h5": "484accf2e6c51b7db091516df52063b6ee69e161d06a063f754d50dc9b889e0b",
        "MIST_2.5_EEPtrk_vvcrit0.0.h5": "18a25ec2489c539a952e906f5ef80bd9230b4e74e7bd5610667faec33f7821a1",
        "MIST_2.5_EEPtrk_vvcrit0.4.h5": "e993bd12881c98aa69975df6ca625f9357a32941aa74cfe88f9e977f42915180",
        "MIST_2.5_iso_vvcrit0.0.h5": "e74de3ede34e336b070043fb041d9bdfc91df99ef251807a0e67909201f8d7b3",
        "MIST_2.5_iso_vvcrit0.4.h5": "5be8753b8b3cdd0c568f1e6542b70418e5a87d248e0b9663d0e8432d8ee7682f",
        # PARSEC v2.0 tracks & isochrones (all 7 rotation rates, 0.10 Msun+)
        "PARSEC_2.0_EEPtrk_rot0.00.h5": "77a69882db4f367cd1a7cac4adccfedbe6d827ee85abe35f03e5ae1e9bb97dd2",
        "PARSEC_2.0_EEPtrk_rot0.30.h5": "b83cc4616a0dda654ec60ef144364347aa044a88fc96fb96d24da0dc1fa4289b",
        "PARSEC_2.0_EEPtrk_rot0.60.h5": "d2e4423ab2637ca949a86447a52faaed49aa733305630a6a29c45fddddcbc142",
        "PARSEC_2.0_EEPtrk_rot0.80.h5": "1902e4a5fac71e0f008b685722222869d17e82ed9b13b58bb37007f27ac65899",
        "PARSEC_2.0_EEPtrk_rot0.90.h5": "0c54f6f804eda38bc64af7924cd489e8b0b3aad39b3964d89fbf8967da55d07a",
        "PARSEC_2.0_EEPtrk_rot0.95.h5": "d1258f9b087566d889eac2d5d7ae6b25b7105e9af2c7fc92879104f442b83602",
        "PARSEC_2.0_EEPtrk_rot0.99.h5": "605cb3d0dec75312a0145c07bff307490d89d110502c4bd3e1cae8647f4bdbb9",
        "PARSEC_2.0_iso_rot0.00.h5": "dadd78f6395ff91e92476b61beeb402ea72919951628ce2816d9090278e6e9e5",
        "PARSEC_2.0_iso_rot0.30.h5": "2a8a1512e91f9e2b6ebabb7fae0bde93bca0c0988335c6af8112e9881862b83d",
        "PARSEC_2.0_iso_rot0.60.h5": "2175c6fe36090965275d80b0915f46128f09b6c17941ef5201e295c368d1a270",
        "PARSEC_2.0_iso_rot0.80.h5": "bec3afba4d6b8678a3000c8182506eefd245d32b98d98925b35630ffc7b5841c",
        "PARSEC_2.0_iso_rot0.90.h5": "8ababae216ef6ad4c6a2afc34a449e6e892c0a0f051cedd248bed299adf043f4",
        "PARSEC_2.0_iso_rot0.95.h5": "a172c71e05679a35b98260f807982483484cbed1f223228bfec49dbc144240ce",
        "PARSEC_2.0_iso_rot0.99.h5": "d8a1d3fce942c7a0b5d050fa8b9307ce3ad9060fbbfaf6754e61920b61d82427",
    },
    env="ASTRO_BRUTUS_DATA_DIR",  # Environment variable to override cache path
    retry_if_failed=3,  # Retry downloads up to 3 times if they fail
)

# Customize the URLs for each file using their DOIs (Dataverse) and Zenodo URLs
strato.urls = {
    **{
        k: f"{strato.base_url}:persistentId?persistentId=doi:{v}"
        for k, v in _dois.items()
    },
    **_zenodo_urls,
}

# File names of the options of each fetch_* function.
# Short family aliases ("MIST", "MIST_2.5", "MIST_1.2", "PARSEC", "PARSEC_2.0")
# select the legacy non-rotating (v/vcrit = 0.0 / omega_i = 0.00) default for
# that grid family; explicit rotation keys select any other rotation rate.
_ISOS = {
    "MIST": "MIST_2.5_iso_vvcrit0.0.h5",
    "MIST_1.2": "MIST_1.2_iso_vvcrit0.0.h5",
    "MIST_1.2_vvcrit0.0": "MIST_1.2_iso_vvcrit0.0.h5",
    "MIST_1.2_vvcrit0.4": "MIST_1.2_iso_vvcrit0.4.h5",
    "MIST_2.5": "MIST_2.5_iso_vvcrit0.0.h5",
    "MIST_2.5_vvcrit0.0": "MIST_2.5_iso_vvcrit0.0.h5",
    "MIST_2.5_vvcrit0.4": "MIST_2.5_iso_vvcrit0.4.h5",
    "PARSEC": "PARSEC_2.0_iso_rot0.00.h5",
    "PARSEC_2.0": "PARSEC_2.0_iso_rot0.00.h5",
    "PARSEC_2.0_rot0.00": "PARSEC_2.0_iso_rot0.00.h5",
    "PARSEC_2.0_rot0.30": "PARSEC_2.0_iso_rot0.30.h5",
    "PARSEC_2.0_rot0.60": "PARSEC_2.0_iso_rot0.60.h5",
    "PARSEC_2.0_rot0.80": "PARSEC_2.0_iso_rot0.80.h5",
    "PARSEC_2.0_rot0.90": "PARSEC_2.0_iso_rot0.90.h5",
    "PARSEC_2.0_rot0.95": "PARSEC_2.0_iso_rot0.95.h5",
    "PARSEC_2.0_rot0.99": "PARSEC_2.0_iso_rot0.99.h5",
}
_TRACKS = {
    "MIST": "MIST_2.5_EEPtrk_vvcrit0.0.h5",
    "MIST_1.2": "MIST_1.2_EEPtrk.h5",
    "MIST_1.2_vvcrit0.0": "MIST_1.2_EEPtrk.h5",
    "MIST_1.2_vvcrit0.4": "MIST_1.2_EEPtrk_vvcrit0.4.h5",
    "MIST_2.5": "MIST_2.5_EEPtrk_vvcrit0.0.h5",
    "MIST_2.5_vvcrit0.0": "MIST_2.5_EEPtrk_vvcrit0.0.h5",
    "MIST_2.5_vvcrit0.4": "MIST_2.5_EEPtrk_vvcrit0.4.h5",
    "PARSEC": "PARSEC_2.0_EEPtrk_rot0.00.h5",
    "PARSEC_2.0": "PARSEC_2.0_EEPtrk_rot0.00.h5",
    "PARSEC_2.0_rot0.00": "PARSEC_2.0_EEPtrk_rot0.00.h5",
    "PARSEC_2.0_rot0.30": "PARSEC_2.0_EEPtrk_rot0.30.h5",
    "PARSEC_2.0_rot0.60": "PARSEC_2.0_EEPtrk_rot0.60.h5",
    "PARSEC_2.0_rot0.80": "PARSEC_2.0_EEPtrk_rot0.80.h5",
    "PARSEC_2.0_rot0.90": "PARSEC_2.0_EEPtrk_rot0.90.h5",
    "PARSEC_2.0_rot0.95": "PARSEC_2.0_EEPtrk_rot0.95.h5",
    "PARSEC_2.0_rot0.99": "PARSEC_2.0_EEPtrk_rot0.99.h5",
}
_DUSTMAPS = {"bayestar19": "bayestar2019_v1.h5"}
_GRIDS = {
    "mist_v9": "grid_mist_v9.h5",
    "mist_v8": "grid_mist_v8.h5",
    "bayestar_v5": "grid_bayestar_v5.h5",
}
_OFFSETS = {
    "mist_v9": "offsets_mist_v9.txt",
    "mist_v8": "offsets_mist_v8.txt",
    "bayestar_v5": "offsets_bs_v9.txt",
    "mist_v2.5_open_stitch_r2000": "offsets_mist_v2.5_open_stitch_r2000.txt",
    "parsec_v2.0_open_stitch_r2000": "offsets_parsec_v2.0_open_stitch_r2000.txt",
}
_NNS = {
    "c3k": "nn_c3k.h5",
    "bosz2024": "nn_bosz2024.h5",
    "marcs_bosz": "nn_marcs_bosz.h5",
    "atlas9_bosz": "nn_atlas9_bosz.h5",
    "atlas9_ck03": "nn_atlas9_ck03.h5",
    "phoenix_newera": "nn_phoenix_newera.h5",
    "tlusty_ob": "nn_tlusty_ob.h5",
    "open_stitch": "nn_open_stitch.h5",
    "c3k_v1.3": "nn_c3k_v1.3.h5",
    "bosz2024_r2000": "bosz2024_r2000.h5",
    "marcs_bosz_r2000": "marcs_bosz_r2000.h5",
    "atlas9_bosz_r2000": "atlas9_bosz_r2000.h5",
    "atlas9_ck03_r2000": "atlas9_ck03_r2000.h5",
    "phoenix_newera_r2000": "phoenix_newera_r2000.h5",
    "tlusty_ob_r2000": "tlusty_ob_r2000.h5",
    "open_stitch_r2000": "open_stitch_r2000.h5",
    "c3k_v1.3_r2000": "c3k_v1.3_r2000.h5",
}
_FILTERS = {
    "v1": "filters_v1.h5",
    "spherex_v1": "spherex_filters_v1.h5",
}
_CALIBRATIONS = {
    "parsec_v2.0_open_stitch_r2000": "cal_parsec_v2.0_open_stitch_r2000.h5",
    "mist_v2.5_open_stitch_r2000": "cal_mist_v2.5_open_stitch_r2000.h5",
    "tracks_parsec_v2.0_open_stitch_r2000": "corrections_parsec_v2.0_open_stitch_r2000.h5",
    "tracks_mist_v2.5_open_stitch_r2000": "corrections_mist_v2.5_open_stitch_r2000.h5",
    "tier1_parsec_v2.0_open_stitch_r2000": "corrections_parsec_v2.0_open_stitch_r2000.txt",
    "tier1_mist_v2.5_open_stitch_r2000": "corrections_mist_v2.5_open_stitch_r2000.txt",
}

# Files without a download URL yet raise NotImplementedError in fetch_* until
# added to _dois or _zenodo_urls above; until then they are found locally in
# strato.abspath or data/DATAFILES (see _find_data_file).
_NOT_HOSTED = set(strato.registry) - set(strato.urls)


def _find_data_file(possible_names, fetcher=None):
    """Return the path of the first of `possible_names` found in a data directory.

    The search order is the brutus download directory (`strato.path`, which
    ``ASTRO_BRUTUS_DATA_DIR`` sets), then ``data/DATAFILES`` in the repository.
    `fetcher` names the ``brutus.data`` function that downloads the file, for
    the error message.
    """
    dirs = [
        strato.abspath,
        pathlib.Path(__file__).resolve().parents[3] / "data" / "DATAFILES",
    ]
    for name in possible_names:
        for directory in dirs:
            path = directory / name
            if path.is_file():  # False for a directory or a broken symlink
                return path
    hint = f" Run brutus.data.{fetcher}() to download it." if fetcher else ""
    raise FileNotFoundError(
        f"Could not find any of {list(possible_names)} in the brutus data "
        f"directory {dirs[0]} (strato.path, set by ASTRO_BRUTUS_DATA_DIR) or in "
        f"{dirs[1]}.{hint}"
    )


def _file_name(files, argument, value):
    """Return the file name of option `value` of `argument`."""
    if value not in files:
        raise ValueError(f"{argument} must be one of {list(files)}; got {value!r}.")
    return files[value]


def _fetch(name, symlink_dir):
    """
    Fetch file using Pooch, creating a symlink at symlink_dir.

    This internal helper function downloads the requested file using the
    Pooch registry and creates a symbolic link in the target directory.

    Parameters
    ----------
    name : str
        Name of the file to fetch from the registry.
    symlink_dir : str or pathlib.Path
        Directory where the symlink should be created.

    Returns
    -------
    target_path : pathlib.Path
        Path to the symlinked file in the target directory.
    """
    import os
    import shutil

    if name in _NOT_HOSTED:
        raise NotImplementedError(
            f"{name} is not hosted yet; place it in the brutus data directory "
            f"({strato.abspath}, set by ASTRO_BRUTUS_DATA_DIR) or in data/DATAFILES."
        )
    # Skip SHA256 verification only when BRUTUS_SKIP_HASH_CHECK=1 is set
    # explicitly, because keying off a generic CI variable would disable
    # integrity checks for downstream packages running in CI.
    if os.environ.get("BRUTUS_SKIP_HASH_CHECK") == "1":
        cache_path = pathlib.Path(strato.path) / name
        if cache_path.exists():
            size_mb = cache_path.stat().st_size / (1024 * 1024)
            print(
                f"    Using cached {name} ({size_mb:.1f} MB) - skipping SHA verification"
            )
            fpath = cache_path
        else:
            print(f"    {name} not in cache - downloading...")
            fpath = pathlib.Path(strato.fetch(name, progressbar=True))
    else:
        fpath = pathlib.Path(strato.fetch(name, progressbar=True))

    target_path = pathlib.Path(symlink_dir).resolve() / name
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove a dangling symlink first because Path.exists() returns False for
    # broken links and symlink_to() would otherwise raise FileExistsError.
    if target_path.is_symlink() and not target_path.exists():
        target_path.unlink()
    # Replace any pre-existing regular file whose size differs from the
    # hash-verified cache copy (such as a truncated leftover from an
    # interrupted copy).
    if target_path.exists() and not target_path.is_symlink():
        try:
            same_file = target_path.samefile(fpath)
        except OSError:
            same_file = False
        if not same_file and target_path.stat().st_size != fpath.stat().st_size:
            target_path.unlink()
    if not target_path.exists() and not target_path.is_symlink():
        try:
            target_path.symlink_to(fpath)
        except OSError:
            # Fall back to an atomic temp-file copy when the filesystem or
            # privilege level does not support symlinks.
            tmp_path = target_path.with_name(f"{target_path.name}.tmp{os.getpid()}")
            try:
                shutil.copy2(fpath, tmp_path)
                os.replace(tmp_path, target_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

    return target_path


def fetch_isos(iso="MIST_1.2_vvcrit0.0", *, target_dir="."):
    """
    Download isochrone files to target directory.

    Parameters
    ----------
    iso : str, optional
        The desired isochrone file. Available options:

        - 'MIST_1.2_vvcrit0.0' (alias 'MIST_1.2', default) : Non-rotating
          MIST v1.2 isochrones
        - 'MIST_1.2_vvcrit0.4' : Rotating MIST v1.2 isochrones
        - 'MIST' (alias 'MIST_2.5', 'MIST_2.5_vvcrit0.0') : Non-rotating MIST v2.5
          isochrones, [alpha/Fe] from -0.2 to +0.6
        - 'MIST_2.5_vvcrit0.4' : Rotating MIST v2.5 isochrones
        - 'PARSEC' (alias 'PARSEC_2.0', 'PARSEC_2.0_rot0.00') :
          Non-rotating PARSEC v2.0 isochrones
        - 'PARSEC_2.0_rot0.30' .. 'PARSEC_2.0_rot0.99' : Rotating PARSEC v2.0
          isochrones (omega_i = 0.30, 0.60, 0.80, 0.90, 0.95, 0.99)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded isochrone file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_isos
    >>> iso_path = fetch_isos(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded isochrones to: {iso_path}")

    >>> # Download rotating models
    >>> rotating_path = fetch_isos('MIST_1.2_vvcrit0.4', target_dir='./data/DATAFILES/')
    """
    return _fetch(_file_name(_ISOS, "iso", iso), target_dir)


def fetch_tracks(track="MIST_1.2_vvcrit0.0", *, target_dir="."):
    """
    Download EEP (Equivalent Evolutionary Point) track files to target directory.

    Parameters
    ----------
    track : str, optional
        The desired track file. Available options:

        - 'MIST_1.2_vvcrit0.0' (alias 'MIST_1.2', default) : Non-rotating
          MIST v1.2 tracks
        - 'MIST_1.2_vvcrit0.4' : Rotating MIST v1.2 tracks
        - 'MIST' (alias 'MIST_2.5', 'MIST_2.5_vvcrit0.0') : Non-rotating MIST v2.5
          tracks, [alpha/Fe] from -0.2 to +0.6
        - 'MIST_2.5_vvcrit0.4' : Rotating MIST v2.5 tracks
        - 'PARSEC' (alias 'PARSEC_2.0', 'PARSEC_2.0_rot0.00') :
          Non-rotating PARSEC v2.0 tracks in the MIST EEP layout
        - 'PARSEC_2.0_rot0.30' .. 'PARSEC_2.0_rot0.99' : Rotating PARSEC v2.0
          tracks (omega_i = 0.30, 0.60, 0.80, 0.90, 0.95, 0.99)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded evolutionary track file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_tracks
    >>> track_path = fetch_tracks(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded tracks to: {track_path}")
    """
    return _fetch(_file_name(_TRACKS, "track", track), target_dir)


def fetch_dustmaps(dustmap="bayestar19", *, target_dir="."):
    """
    Download 3D dust extinction map files to target directory.

    Parameters
    ----------
    dustmap : str, optional
        The desired dust map file. Available options:

        - 'bayestar19' (default) : Bayestar dust map from Green et al. (2019)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded dust map file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_dustmaps
    >>> dust_path = fetch_dustmaps(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded dust map to: {dust_path}")
    """
    return _fetch(_file_name(_DUSTMAPS, "dustmap", dustmap), target_dir)


def fetch_grids(grid="mist_v9", *, target_dir="."):
    """
    Download pre-computed stellar model grids to the target directory.

    Parameters
    ----------
    grid : str, optional
        The desired grid file. Available options:

        - 'mist_v9' (default) : MIST v1.2 with empirical corrections (v9)
        - 'mist_v8' : MIST v1.2 with empirical corrections (v8)
        - 'bayestar_v5' : Bayestar models (v5)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded stellar model grid file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_grids
    >>> grid_path = fetch_grids(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded model grid to: {grid_path}")

    >>> # Download older version
    >>> old_grid = fetch_grids('mist_v8', target_dir='./data/DATAFILES/')
    """
    return _fetch(_file_name(_GRIDS, "grid", grid), target_dir)


def fetch_offsets(grid="mist_v9", *, target_dir="."):
    """
    Download empirical photometric offset files to the target directory.

    Parameters
    ----------
    grid : str, optional
        The associated model grid for the offsets. Available options:

        - 'mist_v9' (default) : Offsets for MIST v1.2 with corrections (v9)
        - 'mist_v8' : Offsets for MIST v1.2 with corrections (v8)
        - 'bayestar_v5' : Offsets for Bayestar models (v5)
        - 'parsec_v2.0_open_stitch_r2000' : Pure survey zero-points for
          PARSEC v2.0 + ``open_stitch_r2000``
        - 'mist_v2.5_open_stitch_r2000' : Pure survey zero-points for
          MIST v2.5 + ``open_stitch_r2000``

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded photometric offset file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_offsets
    >>> offset_path = fetch_offsets(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded offsets to: {offset_path}")
    """
    return _fetch(_file_name(_OFFSETS, "grid", grid), target_dir)


def fetch_nns(model="c3k", *, target_dir="."):
    """
    Download pre-trained neural network model files (used for fast spectral energy
    distribution prediction) to target directory.

    Parameters
    ----------
    model : str, optional
        The desired neural network model file. Available options:

        - 'c3k' (default) : Original `FastNNPredictor` trained on C3K models
        - 'bosz2024', 'marcs_bosz', 'atlas9_bosz', 'atlas9_ck03',
          'phoenix_newera', 'tlusty_ob', 'open_stitch', 'c3k_v1.3' :
          Lightweight single-passband `FastNNPredictor` bolometric-correction
          networks (Gordon+2023 extinction)
        - 'bosz2024_r2000', 'marcs_bosz_r2000', 'atlas9_bosz_r2000',
          'atlas9_ck03_r2000', 'phoenix_newera_r2000', 'tlusty_ob_r2000',
          'open_stitch_r2000', 'c3k_v1.3_r2000' : Full R = 2000 spectral
          emulators for `brutus.core.spectral.SpectralPredictor`

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded neural network file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_nns
    >>> nn_path = fetch_nns(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded neural network to: {nn_path}")
    """
    return _fetch(_file_name(_NNS, "model", model), target_dir)


def fetch_filters(version="v1", *, target_dir="."):
    """
    Download the filter curves and Vega spectrum used by spectral SED
    predictors to the target directory.

    The file holds the curve of every filter in
    `brutus.data.filters.ALL_FILTERS` and the CALSPEC Vega spectrum, read by
    `brutus.data.load_filters` and `brutus.data.load_vega`.

    Parameters
    ----------
    version : str, optional
        The desired file version. Available options:

        - 'v1' (default) : ``filters_v1.h5`` (88 survey passbands and Vega)
        - 'spherex_v1' : ``spherex_filters_v1.h5`` (102 NASA/IPAC SPHEREx LVF
          channels)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded filter file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.
    NotImplementedError
        While the file is not hosted.
    """
    return _fetch(_file_name(_FILTERS, "version", version), target_dir)


def fetch_calibrations(cal="parsec_v2.0_open_stitch_r2000", *, target_dir="."):
    """
    Download empirical spectral or evolutionary-track calibration files to the
    target directory.

    Parameters
    ----------
    cal : str, optional
        The desired calibration file. Available options:

        - 'parsec_v2.0_open_stitch_r2000' (default) : Pre-passband spectral
          calibration and covariance for PARSEC v2.0 + ``open_stitch_r2000``
        - 'mist_v2.5_open_stitch_r2000' : Pre-passband spectral calibration
          and covariance for MIST v2.5 + ``open_stitch_r2000``
        - 'tracks_parsec_v2.0_open_stitch_r2000' : Local B-spline track
          corrections (Tier 2 HDF5) for PARSEC v2.0 + ``open_stitch_r2000``
        - 'tracks_mist_v2.5_open_stitch_r2000' : Local B-spline track
          corrections (Tier 2 HDF5) for MIST v2.5 + ``open_stitch_r2000``
        - 'tier1_parsec_v2.0_open_stitch_r2000' : Global 4-parameter track
          corrections (Tier 1 text) for PARSEC v2.0 + ``open_stitch_r2000``
        - 'tier1_mist_v2.5_open_stitch_r2000' : Global 4-parameter track
          corrections (Tier 1 text) for MIST v2.5 + ``open_stitch_r2000``

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded calibration file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.
    NotImplementedError
        While the file is not hosted.
    """
    return _fetch(_file_name(_CALIBRATIONS, "cal", cal), target_dir)
