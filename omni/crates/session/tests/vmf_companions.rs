//! An imported `.vmf` brings its own textures along, and the first save takes them into the project.

use std::fs;
use std::path::PathBuf;

use omni_session::Session;

const PLANES: [&str; 6] = [
    "(0 64 64) (64 64 64) (64 0 64)",
    "(0 0 0) (64 0 0) (64 64 0)",
    "(0 64 64) (0 0 64) (0 0 0)",
    "(64 64 0) (64 0 0) (64 0 64)",
    "(64 64 64) (0 64 64) (0 64 0)",
    "(64 0 0) (0 0 0) (0 0 64)",
];

fn cube(material: &str) -> String {
    let sides: String = PLANES
        .iter()
        .enumerate()
        .map(|(i, plane)| {
            format!(
                "side\n{{\n\"id\" \"{}\"\n\"plane\" \"{plane}\"\n\"material\" \"{material}\"\n\
                 \"uaxis\" \"[1 0 0 0] 0.25\"\n\"vaxis\" \"[0 -1 0 0] 0.25\"\n\
                 \"lightmapscale\" \"16\"\n\"smoothing_groups\" \"0\"\n}}\n",
                i + 1
            )
        })
        .collect();
    format!(
        "world\n{{\n\"id\" \"1\"\n\"classname\" \"worldspawn\"\nsolid\n{{\n\"id\" \"2\"\n{sides}}}\n}}\n"
    )
}

/// Files copied when a map using `material` lies beside `<materials_root>/<folder>/<vmt>` and `<vtf>`.
fn copied(
    tag: &str,
    materials_root: &str,
    material: &str,
    folder: &str,
    vmt: &str,
    vtf: &str,
) -> Vec<String> {
    let base: PathBuf =
        std::env::temp_dir().join(format!("omni_companions_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let textures = base.join(materials_root).join(folder);
    fs::create_dir_all(&textures).expect("folder");
    // The comment is Latin-1, as written by old tools.
    let text = b"// Gr\xfcn\n\"LightmappedGeneric\"\n{\n\"$basetexture\" \"mymap/wall\"\n}\n";
    fs::write(textures.join(vmt), text).expect("vmt");
    fs::write(textures.join(vtf), "VTF").expect("vtf");
    let vmf = base.join("map.vmf");
    fs::write(&vmf, cube(material)).expect("vmf");
    let project = base.join("map.mapire");
    let mut session = Session::import_vmf(&vmf).expect("import");
    session.save_as(&project).expect("save");
    let out = project.join(".omni_assets").join("game").join("materials");
    let mut names: Vec<String> = fs::read_dir(out.join("mymap"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    drop(session);
    let _ = fs::remove_dir_all(&base);
    names
}

#[test]
fn the_first_save_takes_textures_along_whatever_their_capital_letters() {
    let both = ["wall.vmt", "wall.vtf"];
    let lower = copied(
        "lower",
        "materials",
        "mymap/wall",
        "mymap",
        "wall.vmt",
        "wall.vtf",
    );
    assert_eq!(lower, both);
    let mixed = copied(
        "mixed",
        "Materials",
        "MYMAP/WALL",
        "MyMap",
        "Wall.vmt",
        "WALL.VTF",
    );
    assert_eq!(mixed, both);
}
