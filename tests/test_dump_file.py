import copy
import gzip

import numpy
import pytest

import lammpsio

try:
    import pyzstd  # noqa: F401

    has_pyzstd = True
except ModuleNotFoundError:
    has_pyzstd = False

try:
    import lammps

    has_lammps = True
except ImportError:
    has_lammps = False


@pytest.mark.parametrize("sort_ids", [False, True])
@pytest.mark.parametrize("shuffle_ids", [False, True])
@pytest.mark.parametrize("compression_extension", ["", ".gz", ".zst"])
def test_dump_file_min(snap, compression_extension, shuffle_ids, sort_ids, tmp_path):
    if not has_pyzstd and compression_extension == ".zst":
        pytest.skip("pyzstd not installed")

    # create file with 2 snapshots with defaults, changing N & step
    snap_2 = lammpsio.Snapshot(snap.N + 2, snap.box, snap.step + 1)
    snaps = [snap, snap_2]
    if shuffle_ids:
        for s in snaps:
            s.id = s.id[::-1]

    filename = tmp_path / f"atoms.lammpstrj{compression_extension}"
    schema = {"id": 0, "position": (1, 2, 3)}
    f = lammpsio.DumpFile.create(filename, schema, snaps)
    assert filename.exists
    assert len(f) == 2

    # read it back in and check snapshots
    f2 = lammpsio.DumpFile(filename, sort_ids=sort_ids)
    read_snaps = [s for s in f2]
    for i in range(2):
        assert read_snaps[i].N == snaps[i].N
        assert read_snaps[i].step == snaps[i].step
        assert numpy.allclose(read_snaps[i].box.low, snaps[i].box.low)
        assert numpy.allclose(read_snaps[i].box.high, snaps[i].box.high)
        if snaps[i].box.tilt is not None:
            assert numpy.allclose(read_snaps[i].box.tilt, snaps[i].box.tilt)
        else:
            assert read_snaps[i].box.tilt is None
        if shuffle_ids:
            assert read_snaps[i].has_id()
            if sort_ids:
                assert numpy.allclose(read_snaps[i].id, numpy.arange(1, snaps[i].N + 1))
            else:
                assert numpy.allclose(
                    read_snaps[i].id, numpy.arange(1, snaps[i].N + 1)[::-1]
                )
        else:
            assert not read_snaps[i].has_id()
        assert read_snaps[i].has_position()
        assert numpy.allclose(read_snaps[i].position, 0)
        assert not read_snaps[i].has_image()
        assert not read_snaps[i].has_velocity()
        assert not read_snaps[i].has_typeid()
        assert not read_snaps[i].has_mass()
        assert not read_snaps[i].has_molecule()
        assert not read_snaps[i].has_charge()


@pytest.mark.parametrize("sort_ids", [False, True])
@pytest.mark.parametrize("shuffle_ids", [False, True])
@pytest.mark.parametrize("compression_extension", ["", ".gz", ".zst"])
def test_dump_file_all(snap, compression_extension, shuffle_ids, sort_ids, tmp_path):
    if not has_pyzstd and compression_extension == ".zst":
        pytest.skip("pyzstd not installed")

    snap.position = [[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6], [0.7, 0.8, 0.9]]
    snap.image = [[1, 2, 3], [-4, -5, -6], [7, 8, 9]]
    snap.velocity = [[-3, -2, -1], [6, 5, 4], [9, 8, 7]]
    snap.typeid = [2, 1, 2]
    snap.mass = [3, 2, 3]
    snap.molecule = [2, 0, 1]
    snap.charge = [-1, 0, 1]

    snap_2 = lammpsio.Snapshot(snap.N, snap.box, snap.step + 1)
    snap_2.position = snap.position[::-1]
    snap_2.image = snap.image[::-1]
    snap_2.velocity = snap.velocity[::-1]
    snap_2.typeid = snap.typeid[::-1]
    snap_2.mass = snap.mass[::-1]
    snap_2.molecule = snap.molecule[::-1]
    snap_2.charge = snap.charge[::-1]
    snaps = [snap, snap_2]

    if shuffle_ids:
        for s in snaps:
            s.id = s.id[::-1]
        if sort_ids:
            order = numpy.arange(snap.N)[::-1]
        else:
            order = numpy.arange(snap.N)
    else:
        order = numpy.arange(snap.N)

    # create file with 2 snapshots
    schema = {
        "id": 13,
        "position": (11, 10, 12),
        "image": (9, 8, 7),
        "velocity": (4, 5, 6),
        "typeid": 3,
        "mass": 2,
        "molecule": 1,
        "charge": 0,
    }

    filename = tmp_path / f"atoms.lammpstrj{compression_extension}"
    f = lammpsio.DumpFile.create(filename, schema, snaps)
    assert filename.exists
    assert len(f) == 2

    # read it back in and check snapshots
    f2 = lammpsio.DumpFile(filename, sort_ids=sort_ids)
    read_snaps = [s for s in f2]
    for i, s in enumerate(f):
        assert read_snaps[i].N == snaps[i].N
        assert read_snaps[i].step == snaps[i].step
        assert numpy.allclose(read_snaps[i].box.low, snaps[i].box.low)
        assert numpy.allclose(read_snaps[i].box.high, snaps[i].box.high)
        if snaps[i].box.tilt is not None:
            assert numpy.allclose(read_snaps[i].box.tilt, snaps[i].box.tilt)
        else:
            assert read_snaps[i].box.tilt is None
        if shuffle_ids:
            assert read_snaps[i].has_id()
            if sort_ids:
                assert numpy.allclose(read_snaps[i].id, numpy.arange(1, snaps[i].N + 1))
            else:
                assert numpy.allclose(
                    read_snaps[i].id, numpy.arange(1, snaps[i].N + 1)[::-1]
                )
        else:
            assert not read_snaps[i].has_id()
        assert read_snaps[i].has_position()
        assert numpy.allclose(read_snaps[i].position, snaps[i].position[order])
        assert read_snaps[i].has_image()
        assert numpy.allclose(read_snaps[i].image, snaps[i].image[order])
        assert read_snaps[i].has_velocity()
        assert numpy.allclose(read_snaps[i].velocity, snaps[i].velocity[order])
        assert read_snaps[i].has_typeid()
        assert numpy.allclose(read_snaps[i].typeid, snaps[i].typeid[order])
        assert read_snaps[i].has_mass()
        assert numpy.allclose(read_snaps[i].mass, snaps[i].mass[order])
        assert read_snaps[i].has_molecule()
        assert numpy.allclose(read_snaps[i].molecule, snaps[i].molecule[order])
        assert read_snaps[i].has_charge()
        assert numpy.allclose(read_snaps[i].charge, snaps[i].charge[order])


def test_copy_from(snap, tmp_path):
    ref_snap = copy.deepcopy(snap)
    ref_snap.id = [12, 0, 1]
    ref_snap.typeid = [2, 1, 2]
    ref_snap.mass = [3, 2, 3]
    ref_snap.molecule = [2, 0, 1]
    ref_snap.charge = [-1, 0, 1]

    snap.id = [0, 1, 12]
    snap.position = [[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6], [0.7, 0.8, 0.9]]

    filename = tmp_path / "atoms.lammpstrj"
    schema = {"id": 0, "position": (1, 2, 3)}
    lammpsio.DumpFile.create(filename, schema, snap)
    assert filename.exists

    f = lammpsio.DumpFile(filename, schema, copy_from=ref_snap)
    read_snap = [s for s in f][0]

    assert read_snap.N == snap.N
    assert read_snap.step == snap.step
    assert numpy.allclose(read_snap.box.low, snap.box.low)
    assert numpy.allclose(read_snap.box.high, snap.box.high)
    if snap.box.tilt is not None:
        assert numpy.allclose(read_snap.box.tilt, snap.box.tilt)
    else:
        assert read_snap.box.tilt is None
    assert read_snap.has_id()
    assert numpy.allclose(read_snap.id, snap.id)
    assert read_snap.has_position()
    assert numpy.allclose(read_snap.position, snap.position)
    assert not read_snap.has_image()
    assert not read_snap.has_velocity()
    assert read_snap.has_typeid()
    assert numpy.all(read_snap.typeid == [1, 2, 2])
    assert read_snap.has_mass()
    assert numpy.allclose(read_snap.mass, [2, 3, 3])
    assert read_snap.has_molecule()
    assert numpy.all(read_snap.molecule == [0, 1, 2])
    assert read_snap.has_charge()
    assert numpy.allclose(read_snap.charge, [0, 1, -1])


def test_copy_from_topology(snap_8, tmp_path):
    # particle information
    snap_8.id = [1, 2, 3, 4, 5, 6, 7, 8]
    snap_8.typeid = [1, 1, 1, 1, 2, 2, 2, 2]
    snap_8.position = [
        [0, 0, 0],
        [0.1, 0.1, 0.1],
        [0.2, 0.2, 0.2],
        [0.3, 0.3, 0.3],
        [1, 1, 1],
        [1.1, 1.1, 1.1],
        [1.2, 1.2, 1.2],
        [1.3, 1.3, 1.3],
    ]
    # bonds information
    snap_8.bonds = lammpsio.topology.Bonds(N=6, num_types=2)
    snap_8.bonds.id = [1, 2, 3, 4, 5, 6]
    snap_8.bonds.typeid = [1, 2, 1, 2, 1, 2]
    snap_8.bonds.members = [
        [1, 2],
        [2, 3],
        [3, 4],
        [5, 6],
        [6, 7],
        [7, 8],
    ]
    # angles information
    snap_8.angles = lammpsio.topology.Angles(N=4, num_types=2)
    snap_8.angles.id = [1, 2, 3, 4]
    snap_8.angles.typeid = [1, 2, 1, 2]
    snap_8.angles.members = [
        [1, 2, 3],
        [2, 3, 4],
        [5, 6, 7],
        [6, 7, 8],
    ]
    # dihedrals information
    snap_8.dihedrals = lammpsio.topology.Dihedrals(N=2, num_types=2)
    snap_8.dihedrals.id = [1, 2]
    snap_8.dihedrals.typeid = [1, 2]
    snap_8.dihedrals.members = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]
    # impropers information
    snap_8.impropers = lammpsio.topology.Impropers(N=2, num_types=2)
    snap_8.impropers.id = [1, 2]
    snap_8.impropers.typeid = [1, 2]
    snap_8.impropers.members = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]
    # create reference snapshot
    ref_snap_8 = copy.deepcopy(snap_8)

    filename = tmp_path / "atoms.lammpstrj"
    schema = {"id": 0, "position": (1, 2, 3)}
    lammpsio.DumpFile.create(filename, schema, snap_8)
    assert filename.exists

    f = lammpsio.DumpFile(filename, schema, copy_from=ref_snap_8)
    read_snap_8 = [s for s in f][0]

    # test bonds
    assert read_snap_8.has_bonds()
    assert numpy.allclose(read_snap_8.bonds.id, snap_8.bonds.id)
    assert numpy.allclose(read_snap_8.bonds.typeid, snap_8.bonds.typeid)
    assert numpy.allclose(read_snap_8.bonds.members, snap_8.bonds.members)
    # test angles
    assert read_snap_8.has_angles()
    assert numpy.allclose(read_snap_8.angles.id, snap_8.angles.id)
    assert numpy.allclose(read_snap_8.angles.typeid, snap_8.angles.typeid)
    assert numpy.allclose(read_snap_8.angles.members, snap_8.angles.members)
    # test dihedrals
    assert read_snap_8.has_dihedrals()
    assert numpy.allclose(read_snap_8.dihedrals.id, snap_8.dihedrals.id)
    assert numpy.allclose(read_snap_8.dihedrals.typeid, snap_8.dihedrals.typeid)
    assert numpy.allclose(read_snap_8.dihedrals.members, snap_8.dihedrals.members)
    # test impropers
    assert read_snap_8.has_impropers()
    assert numpy.allclose(read_snap_8.impropers.id, snap_8.impropers.id)
    assert numpy.allclose(read_snap_8.impropers.typeid, snap_8.impropers.typeid)
    assert numpy.allclose(read_snap_8.impropers.members, snap_8.impropers.members)


@pytest.mark.parametrize(
    "schema",
    ["x", "x y", "vx", "vx vy", "ix", "ix iy"],
    ids=[
        "position-1d",
        "position-2d",
        "velocity-1d",
        "velocity-2d",
        "image-1d",
        "image-2d",
    ],
)
def test_faulty_dump_schema(tmp_path, schema):
    # test schema
    schema_zeros = " ".join(["0"] * len(schema.split()))
    filename = tmp_path / "atoms.lammpstrj"
    f = open(filename, "w")
    f.write(
        "ITEM: TIMESTEP\n"
        "0\n"
        "ITEM: NUMBER OF ATOMS\n"
        "1\n"
        "ITEM: BOX BOUNDS pp pp pp\n"
        "-7.0 7.0\n"
        "-7.0 7.0\n"
        "-7.0 7.0\n"
        f"ITEM: ATOMS id type {schema}\n"
        f"1 1 {schema_zeros}\n"
    )
    f.close()

    traj = lammpsio.DumpFile(filename)
    with pytest.raises(IOError):
        for snap in traj:
            pass


def test_dump_file_default_format(tmp_path):
    snap = lammpsio.Snapshot(2, lammpsio.Box([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]), 0)
    snap.position = [[1.25e-8, 0.5, 123456.0], [-0.25, 0.0, 1.5]]
    snap.velocity = [[1.0, -2.5e-7, 3.0], [0.0, 4.0, -5.0]]
    snap.image = [[1, 0, -2], [0, 3, 4]]
    snap.typeid = [1, 2]
    snap.molecule = [10, 20]
    snap.mass = [1.5, 2.25e-8]
    snap.charge = [-0.5, 1.75e-9]

    schema = {
        "id": 0,
        "typeid": 1,
        "molecule": 2,
        "mass": 3,
        "charge": 4,
        "position": (5, 6, 7),
        "velocity": (8, 9, 10),
        "image": (11, 12, 13),
    }
    filename = tmp_path / "default_fmt.lammpstrj"
    lammpsio.DumpFile.create(filename, schema, snap)

    lines = filename.read_text().splitlines()
    atoms_idx = next(
        i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS")
    )
    assert lines[atoms_idx + 1] == (
        "1 1 10 1.5 -0.5 1.25e-08 0.5 123456 1 -2.5e-07 3 1 0 -2"
    )
    assert lines[atoms_idx + 2] == "2 2 20 2.25e-08 1.75e-09 -0.25 0 1.5 0 4 -5 0 3 4"

    read_snap = next(iter(lammpsio.DumpFile(filename)))
    assert numpy.allclose(read_snap.position, snap.position, rtol=1e-6, atol=0)
    assert numpy.allclose(read_snap.velocity, snap.velocity, rtol=1e-6, atol=0)
    assert numpy.allclose(read_snap.mass, snap.mass, rtol=1e-6, atol=0)
    assert numpy.allclose(read_snap.charge, snap.charge, rtol=1e-6, atol=0)


def test_dump_file_custom_formats(tmp_path):
    snap = lammpsio.Snapshot(2, lammpsio.Box([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]), 0)
    snap.position = [[0.123456789, -0.5, 1.25], [2.5, 3.125, -4.0]]
    snap.velocity = [[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6]]
    snap.image = [[1, 2, 3], [4, 5, 6]]
    snap.charge = [-0.5, 1.0]
    snap.mass = [1.5, 2.0]

    schema = {
        "id": 0,
        "charge": 1,
        "mass": 2,
        "position": (3, 4, 5),
        "velocity": (6, 7, 8),
        "image": (9, 10, 11),
    }

    # Scalar & uniform vector format overrides
    filename = tmp_path / "custom_fmt.lammpstrj"
    lammpsio.DumpFile.create(
        filename,
        schema,
        snap,
        formats={
            "id": "03d",
            "charge": "+.2f",
            "mass": ".3f",
            "position": ".8f",
            "velocity": ".2e",
        },
    )
    lines = filename.read_text().splitlines()
    atoms_idx = next(
        i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS")
    )
    assert lines[atoms_idx + 1] == (
        "001 -0.50 1.500 0.12345679 -0.50000000 1.25000000 "
        "1.00e-01 2.00e-01 3.00e-01 1 2 3"
    )
    read_snap = next(iter(lammpsio.DumpFile(filename)))
    assert numpy.allclose(read_snap.position, snap.position, rtol=0, atol=1e-8)

    # Per-component 3-tuple overrides for vector keys + gzip round-trip
    filename_vec = tmp_path / "custom_vec.lammpstrj.gz"
    lammpsio.DumpFile.create(
        filename_vec,
        schema,
        snap,
        formats={
            "position": (".2f", ".4f", ".6f"),
            "image": ["02d", "03d", "04d"],
        },
    )
    with gzip.open(filename_vec, "rt") as fh:
        vec_lines = fh.read().splitlines()
    atoms_idx = next(
        i for i, line in enumerate(vec_lines) if line.startswith("ITEM: ATOMS")
    )
    assert vec_lines[atoms_idx + 1] == (
        "1 -0.5 1.5 0.12 -0.5000 1.250000 0.1 0.2 0.3 01 002 0003"
    )
    read_vec = next(iter(lammpsio.DumpFile(filename_vec)))
    assert numpy.all(read_vec.image == snap.image)


def test_dump_file_invalid_formats(tmp_path):
    snap = lammpsio.Snapshot(1, lammpsio.Box([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]), 0)
    schema = {"id": 0, "position": (1, 2, 3)}
    filename = tmp_path / "invalid_fmt.lammpstrj"

    with pytest.raises(ValueError, match="Unknown schema key"):
        lammpsio.DumpFile.create(filename, schema, snap, formats={"unknown": "g"})
    assert not filename.exists()

    with pytest.raises(ValueError, match="must be a string"):
        lammpsio.DumpFile.create(filename, schema, snap, formats={"id": ("d",)})
    assert not filename.exists()

    with pytest.raises(ValueError, match="must be a string or 3-tuple of strings"):
        lammpsio.DumpFile.create(
            filename, schema, snap, formats={"position": (".2f", ".4f")}
        )
    assert not filename.exists()

    with pytest.raises(ValueError, match="must be a string or 3-tuple of strings"):
        lammpsio.DumpFile.create(
            filename, schema, snap, formats={"position": (".2f", 4, ".6f")}
        )
    assert not filename.exists()

    with pytest.raises(ValueError):
        lammpsio.DumpFile.create(
            filename, schema, snap, formats={"position": "invalid"}
        )
    assert not filename.exists()

    with pytest.raises(ValueError):
        lammpsio.DumpFile.create(filename, schema, snap, formats={"position": "d"})
    assert not filename.exists()

    with pytest.raises(ValueError):
        lammpsio.DumpFile.create(
            filename, schema, [], formats={"position": (".2f", "bad", ".4f")}
        )
    assert not filename.exists()


@pytest.mark.lammps
@pytest.mark.parametrize("sort_ids", [False, True])
@pytest.mark.parametrize("shuffle_ids", [False, True])
@pytest.mark.parametrize("compression_extension", ["", ".gz", ".zst"])
@pytest.mark.skipif(not has_lammps, reason="lammps not installed")
def test_dump_file_min_lammps(
    snap, compression_extension, shuffle_ids, sort_ids, tmp_path
):
    if not has_pyzstd and compression_extension == ".zst":
        pytest.skip("pyzstd not installed")

    # create file with 2 snapshots with defaults, changing N & step
    snap.mass = [1, 1, 1]
    snap.step = 0
    snap_2 = lammpsio.Snapshot(snap.N + 2, snap.box, snap.step + 1)
    snap_2.mass = [1, 1, 1, 1, 1]
    snaps = [snap, snap_2]
    if shuffle_ids:
        snap.id = snap.id[::-1]
        # LAMMPS create_atoms gives atom smallest available id
        snap_2.id = numpy.append(snap.id, [4, 5])

    # create file with first snapshot
    filename_data = tmp_path / "atoms.data"
    lammpsio.DataFile.create(filename_data, snap)
    assert filename_data.exists

    # create dump with 2 snapshots in LAMMPS
    filename = tmp_path / f"atoms.lammpstrj{compression_extension}"
    lmps = lammps.lammps(cmdargs=["-log", "none", "-nocite"])

    cmds = []
    cmds += ["units lj"]
    cmds += ["atom_style atomic"]
    cmds += ["boundary p p p"]
    cmds += [f"read_data {filename_data}"]
    cmds += ["timestep 1.0"]

    # Dump setup to capture both frames
    cmds += [f"dump dmp all custom 1 {filename} id x y z"]
    cmds += ["dump_modify dmp first yes"]

    # Dump initial state frame 0
    cmds += ["run 0"]

    # Add two atoms of type 1 at 0, 0, 0
    cmds += ["create_atoms 1 single 0.0 0.0 0.0"]
    cmds += ["create_atoms 1 single 0.0 0.0 0.0"]

    # dump frame 1
    cmds += ["run 1"]

    lmps.commands_list(cmds)
    lmps.close()

    assert filename.exists

    # read it back in and check snapshots
    f = lammpsio.DumpFile(filename, sort_ids=sort_ids)
    assert filename.exists
    assert len(f) == 2
    for read_snap, snap in zip(f, snaps):
        assert read_snap.N == snap.N
        assert read_snap.step == snap.step
        assert numpy.allclose(read_snap.box.low, snap.box.low)
        assert numpy.allclose(read_snap.box.high, snap.box.high)
        if snap.box.tilt is not None:
            assert numpy.allclose(read_snap.box.tilt, snap.box.tilt)
        else:
            assert read_snap.box.tilt is None
        if shuffle_ids:
            assert read_snap.has_id()
            if sort_ids:
                assert numpy.allclose(read_snap.id, numpy.arange(1, snap.N + 1))
            else:
                if snap.N == 3:
                    assert numpy.allclose(
                        read_snap.id, numpy.arange(1, snap.N + 1)[::-1]
                    )
                elif snap.N == 5:
                    assert numpy.allclose(read_snap.id, [3, 2, 1, 4, 5])
        else:
            assert not read_snap.has_id()
        assert read_snap.has_position()
        assert numpy.allclose(read_snap.position, 0)
        assert not read_snap.has_image()
        assert not read_snap.has_velocity()
        assert not read_snap.has_typeid()
        assert numpy.allclose(read_snap.mass, 1)
        assert not read_snap.has_molecule()
        assert not read_snap.has_charge()


@pytest.mark.lammps
@pytest.mark.parametrize("sort_ids", [False, True])
@pytest.mark.parametrize("shuffle_ids", [False, True])
@pytest.mark.parametrize("compression_extension", ["", ".gz", ".zst"])
@pytest.mark.skipif(not has_lammps, reason="lammps not installed")
def test_dump_file_all_lammps(  #
    snap, compression_extension, shuffle_ids, sort_ids, tmp_path
):
    if not has_pyzstd and compression_extension == ".zst":
        pytest.skip("pyzstd not installed")

    snap.step = 0
    snap.position = [[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6], [0.7, 0.8, 0.9]]
    snap.image = [[1, 2, 3], [-4, -5, -6], [7, 8, 9]]
    snap.velocity = [[-3, -2, -1], [6, 5, 4], [9, 8, 7]]
    snap.typeid = [2, 1, 2]
    snap.mass = [3, 2, 3]
    snap.molecule = [1, 2, 3]
    snap.charge = [-1, 0, 1]

    snap_2 = lammpsio.Snapshot(snap.N, snap.box, snap.step + 1)
    snap_2.step = 1
    snap_2.position = snap.position[::-1]
    snap_2.image = snap.image[::-1]
    snap_2.velocity = snap.velocity[::-1]
    snap_2.typeid = snap.typeid[::-1]
    snap_2.mass = snap.mass[::-1]
    snap_2.molecule = snap.molecule[::-1]
    snap_2.charge = snap.charge[::-1]
    snaps = [snap, snap_2]

    if shuffle_ids:
        for s in snaps:
            s.id = s.id[::-1]
        if sort_ids:
            order = numpy.arange(snap.N)[::-1]
        else:
            order = numpy.arange(snap.N)
    else:
        order = numpy.arange(snap.N)

    # create file with first snapshot
    filename_data = tmp_path / "atoms.data"
    lammpsio.DataFile.create(filename_data, snap)
    assert filename_data.exists

    # create dump with 2 snapshots in LAMMPS
    filename = tmp_path / f"atoms.lammpstrj{compression_extension}"
    lmps = lammps.lammps(cmdargs=["-log", "none", "-nocite"])

    cmds = []
    cmds += ["units lj"]
    cmds += ["atom_style full"]
    cmds += ["boundary p p p"]
    cmds += [f"read_data {filename_data}"]
    cmds += ["timestep 1.0"]

    # Dump setup to capture both frames
    cmds += [
        f"dump dmp all custom 1 {filename} id type x y z ix iy iz vx vy vz mass mol q"
    ]
    cmds += ["dump_modify dmp first yes"]

    # Dump initial state (frame 0)
    cmds += ["run 0"]

    # Manually reverse all atom data to match snap_2
    for i in range(snap_2.N):
        cmds += [
            f"set atom {snap_2.id[i]} x {snap_2.position[i, 0]} "
            f"y {snap_2.position[i, 1]} z {snap_2.position[i, 2]}"
        ]
        cmds += [
            f"set atom {snap_2.id[i]} vx {snap_2.velocity[i, 0]} "
            f"vy {snap_2.velocity[i, 1]} vz {snap_2.velocity[i, 2]}"
        ]
        cmds += [f"set atom {snap_2.id[i]} mol {snap_2.molecule[i]}"]
        cmds += [f"set atom {snap_2.id[i]} type {snap_2.typeid[i]}"]
        cmds += [f"set atom {snap_2.id[i]} charge {snap_2.charge[i]}"]
        cmds += [
            f"set atom {snap_2.id[i]} image {snap_2.image[i, 0]} "
            f"{snap_2.image[i, 1]} {snap_2.image[i, 2]}"
        ]

    # Dump reversed state (frame 1)
    cmds += ["run 1"]

    lmps.commands_list(cmds)
    lmps.close()

    assert filename.exists

    # read it back in and check snapshots
    f = lammpsio.DumpFile(filename, sort_ids=sort_ids)
    assert filename.exists
    assert len(f) == 2
    for read_snap, snap in zip(f, snaps):
        assert read_snap.N == snap.N
        assert read_snap.step == snap.step
        assert numpy.allclose(read_snap.box.low, snap.box.low)
        assert numpy.allclose(read_snap.box.high, snap.box.high)
        if snap.box.tilt is not None:
            assert numpy.allclose(read_snap.box.tilt, snap.box.tilt)
        else:
            assert read_snap.box.tilt is None
        if shuffle_ids:
            assert read_snap.has_id()
            if sort_ids:
                assert numpy.allclose(read_snap.id, numpy.arange(1, snap.N + 1))
            else:
                assert numpy.allclose(read_snap.id, numpy.arange(1, snap.N + 1)[::-1])
        else:
            assert not read_snap.has_id()
        assert read_snap.has_position()
        assert numpy.allclose(read_snap.position, snap.position[order])
        assert read_snap.has_image()
        assert numpy.allclose(read_snap.image, snap.image[order])
        assert read_snap.has_velocity()
        assert numpy.allclose(read_snap.velocity, snap.velocity[order])
        assert read_snap.has_typeid()
        assert numpy.allclose(read_snap.typeid, snap.typeid[order])
        assert read_snap.has_mass()
        assert numpy.allclose(read_snap.mass, snap.mass[order])
        assert read_snap.has_molecule()
        assert numpy.allclose(read_snap.molecule, snap.molecule[order])
        assert read_snap.has_charge()
        assert numpy.allclose(read_snap.charge, snap.charge[order])
