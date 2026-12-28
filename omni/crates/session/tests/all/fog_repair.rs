//! The repair of a second, local fog leaves it local: only one fog is the master.

use std::collections::BTreeMap;

use omni_session::{Command, PositionSpec, Session, StarterOptions};

#[test]
fn a_local_fog_is_repaired_without_becoming_a_second_master() {
    let options = StarterOptions::parse("flat:small").expect("spec");
    let mut session = Session::new_from_starter(&options).expect("starter");
    let tunnel = [("spawnflags", "0"), ("fogenable", "1"), ("farz", "-1")];
    session
        .apply(&[Command::Object {
            name: Some("tunnel_fog".to_owned()),
            classname: "env_fog_controller".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 128.0)),
            properties: BTreeMap::from(tunnel.map(|(k, v)| (k.to_owned(), v.to_owned()))),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("tunnel fog");
    session.apply_suggested_fixes(None).expect("repair");

    let fogs = session.map().entities.iter();
    let tunnel = fogs
        .clone()
        .find(|e| e.name.as_deref() == Some("tunnel_fog"))
        .expect("tunnel fog");
    assert_ne!(tunnel.properties["farz"], "-1");
    let masters = fogs.filter(|e| {
        e.classname == "env_fog_controller" && e.properties["spawnflags"].trim() == "1"
    });
    assert_eq!(masters.count(), 1);
}
