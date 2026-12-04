//! Isolated storage regression included only by the test configuration.

use super::*;

#[test]
fn expert_read_traces_use_the_same_roles_on_custom_mounts() {
    const ISOLATED: &str = "DELTAFIN_TEST_TRACE_TIERS";
    if std::env::var_os(ISOLATED).is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "storage::tests::trace_devices::expert_read_traces_use_the_same_roles_on_custom_mounts",
            ])
            .env(ISOLATED, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(result.status.success() && stdout.contains("1 passed"), "{stdout}");
        return;
    }
    let root = TestDirectory::new();
    for (tier, (mount, device)) in [
        ("White", MirrorDev::Internal),
        ("Red", MirrorDev::DirC),
        ("Primary backup", MirrorDev::DirB),
        ("Weights", MirrorDev::Primary),
    ]
    .into_iter()
    .enumerate()
    {
        let path = root.0.join(mount);
        register_tier_dir(tier, &path);
        assert_eq!(
            plan_trace_source(&path.join("L01-E000.bin")),
            trace_src_of(device)
        );
        assert_eq!(trace_src_of_tier(tier), trace_src_of(device));
    }
    assert_eq!(
        plan_trace_source(&root.0.join("unregistered/file.bin")),
        SRC_READ
    );
    assert_eq!(trace_src_of_tier(255), SRC_READ);
}
