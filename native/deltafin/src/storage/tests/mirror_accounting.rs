//! Isolated storage regression included only by the test configuration.

use super::*;

#[test]
fn mirror_scheduler_does_not_charge_failed_catalog_reads() {
    const ISOLATED: &str = "DELTAFIN_TEST_MIRROR_ACCOUNTING";
    if std::env::var_os(ISOLATED).is_none() {
        // Mirror mode is latched per process. Isolate the test rather than
        // changing environment variables under other storage tests.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "storage::tests::mirror_accounting::mirror_scheduler_does_not_charge_failed_catalog_reads",
                "--nocapture",
            ])
            .env(ISOLATED, "1")
            .env("K3_MIRROR_SCHED", "2")
            .env("K3_SPLIT_READ_DEMAND", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "isolated mirror test failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }
    assert_eq!(mirror_sched_mode(), 2);
    let directory = TestDirectory::new();
    directory.write("wrong.bin", &[1, 2, 3, 4, 5]);
    directory.write("valid.bin", &[1, 2, 3, 4]);
    let catalog = DeferredExactCatalog::open(
        &directory.0,
        [
            DeferredSourceName::new("missing.bin").unwrap(),
            DeferredSourceName::new("wrong.bin").unwrap(),
            DeferredSourceName::new("valid.bin").unwrap(),
        ],
        4,
        CachePolicy::Resident,
    )
    .unwrap();
    let reader = Reader::new(1).unwrap();
    assert!(
        reader
            .read_deferred_exact(&catalog, &[0], BufferKind::Other)
            .is_err()
    );
    assert_eq!(
        mirror_outstanding_report(),
        (0, 0, 0, 0),
        "missing file left mirror debt"
    );
    assert!(
        reader
            .read_deferred_exact(&catalog, &[1], BufferKind::Other)
            .is_err()
    );
    assert_eq!(
        mirror_outstanding_report(),
        (0, 0, 0, 0),
        "bad length left mirror debt"
    );
    let (buffers, _) = reader
        .read_deferred_exact(&catalog, &[2], BufferKind::Other)
        .unwrap();
    assert_eq!(buffers.other(), &[1, 2, 3, 4]);
    assert_eq!(mirror_outstanding_report(), (0, 0, 0, 0));
    assert_eq!(mirror_device_split(), (0, 0, 0, 1));
}
