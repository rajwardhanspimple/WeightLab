"""Train on one partition, freeze the proposal, replay once on independent inputs."""
from pathlib import Path
import struct

import numpy as np

from .artifacts import archive, identity, patch
from .fit import features, geometry, match, relative, ridge, rms, train_student
from .implant import combined_id, write_implant
from .probe import ROUTER_SIZE, read_capture
from .quant import bf_decode, bf_encode, decode, encode
from .storage import ROLES, canonical, require, sha

TOP = 8
LIMITS = dict(minHits=8, maxChurn=.05, maxRouteTV=.02, minRetention=.80, maxTrafficGrowth=.03,
              minRms=.70, maxRms=1.35, maxPeakRatio=3., maxRelativeDrift=.65)


def forward(x, weights, profile="qwen4"):
    y = features(x, weights, profile) @ weights["down"].T
    require(np.isfinite(y).all(), "Non-finite expert output")
    return y


def routes(logits):
    require(logits.shape[1] == 256 and np.isfinite(logits).all(), "Invalid router logits")
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :TOP]
    scores = np.take_along_axis(logits, idx, axis=1)
    p = np.exp(scores-scores[:, :1])
    p /= p.sum(1, keepdims=True)
    result = np.zeros_like(logits)
    np.put_along_axis(result, idx, p, axis=1)
    return result


def router_stats(before, after, slot, labels=None):
    a, b = before[:, slot] > 0, after[:, slot] > 0
    tv = np.abs(before-after).sum(1)/2
    counts = (after > 0).sum(0)
    stats = dict(beforeHits=int(a.sum()), hits=int(b.sum()), rate=float(b.mean()), beforeRate=float(a.mean()),
                 newlyRouted=int((~a & b).sum()), dropped=int((a & ~b).sum()),
                 retention=float((a & b).sum()/max(a.sum(), 1)) if a.any() else None,
                 churn=float((a != b).mean()), meanTV=float(tv.mean()), maxTV=float(tv.max()),
                 mass=float(after[:, slot].mean()), unusedSlots=int((counts == 0).sum()),
                 busiestSlot=int(counts.argmax()), busiestRate=float(counts.max()/len(b)))
    if labels is not None:
        for name, mask in (("task", labels), ("control", ~labels)):
            require(mask.sum() >= 32, "Need at least 32 task and control samples per partition")
            stats[name+"Gain"] = float(b[mask].mean()-a[mask].mean())
    return stats


def route_blocks(s, limits=LIMITS):
    problems = []
    if s["hits"] < limits["minHits"]:
        problems.append("insufficient routed examples")
    if s["churn"] > limits["maxChurn"] or s["meanTV"] > limits["maxRouteTV"]:
        problems.append("excessive routing disruption")
    if s["rate"]-s["beforeRate"] > limits["maxTrafficGrowth"] or s.get("controlGain", 0) > .01:
        problems.append("traffic spillover")
    if s["retention"] is not None and s["retention"] < limits["minRetention"]:
        problems.append("original traffic lost")
    return problems


def expert_stats(base, y, mask):
    if not mask.any():
        return None
    ref, out = base[mask], y[mask]
    denom = rms(ref)
    require(denom > 0, "Zero baseline output")
    return dict(rmsRatio=rms(out)/denom, relativeDrift=relative(out, ref),
                peakRatio=float(np.max(np.abs(out))/np.max(np.abs(ref))),
                cosine=float((out*ref).mean() / max(denom*rms(out), 1e-20)))


def expert_blocks(s, limits=LIMITS):
    if s is None:
        return ["no active expert output"]
    problems = []
    if not limits["minRms"] <= s["rmsRatio"] <= limits["maxRms"]:
        problems.append("activation scale outside limits")
    if s["peakRatio"] > limits["maxPeakRatio"]:
        problems.append("output spike")
    if s["relativeDrift"] > limits["maxRelativeDrift"]:
        problems.append("expert output drift")
    return problems


def distill(source_file, report, x, base, receiver, target, original, split):
    """Fit all three new projections to a projected, full-width donor. No random data."""
    src, raw = archive(source_file)
    require(identity(src, raw) == report["sourceId"], "Teacher archive does not match the patch")
    donor = decode(src, raw)
    g, u, d = geometry(src, raw, donor, target["hidden"], None)
    projected = dict(gate=g, up=u, down=d.T)
    hidden = features(x, projected, src["profile"])
    mentor = hidden @ d
    mentor *= rms(base[:split])/max(rms(mentor[:split]), 1e-12)
    require(np.isfinite(mentor).all() and rms(mentor[:split]) > 0, "Unusable projected teacher")
    # Select features from training rows only. Fit independent gate/up regressors,
    # then solve the output projection and refine all three through the quantizer.
    importance = np.linalg.norm(hidden[:split], axis=0)*np.linalg.norm(d, axis=1)
    idx = np.argsort(-importance, kind="stable")[:target["inner"]]
    train = x[:split]
    y = mentor[:split]
    z = train @ np.vstack([g[idx], u[idx]]).T
    regressors = ridge(train, z, damping=.02).T
    w = {k: match(v, receiver[k]) for k, v in zip(("gate", "up"), np.split(regressors, 2))}
    w["down"] = ridge(features(train, w, "qwen4"), y, damping=.05).T
    w = train_student(train, y, w, target, original, steps=16)
    from .refinement import refine
    _, packed, _ = refine(w, train, y, target, original)
    return decode(target, packed), mentor, packed


def write_student(path, t, packed):
    # Research export only. No router or other slots, distinct from a staged implant.
    fields = {"__metadata__": {"scope": "isolated experimental student"}}
    payload = bytearray()
    for key, rec in sorted(t["records"].items(), key=lambda kv: kv[1]["offset"]):
        start = len(payload)
        payload.extend(packed[key])
        # An isolated archive has one slot, even when the original tensor
        # stacks many slots or stores gate and up in a shared row block.
        name, shape = rec["name"], rec["shape"]
        if "storageShape" in rec:
            name = key
        elif t["profile"] == "inkling" and shape[0] == 384:
            shape = shape[1:] or []
        fields[name] = dict(dtype=rec["dtype"], shape=shape, data_offsets=[start, len(payload)])
    body = canonical(fields)
    body += b" "*(-len(body) % 8)
    with path.open("xb") as file:
        file.write(struct.pack("<Q", len(body))+body+payload)



def tune(x, gate, slot, focus, signal):
    """Learn a bounded single-row update. With no labels, use response strength only as a proxy."""
    logits = x @ gate.T
    ref = routes(logits)
    labelled = focus is not None
    if not labelled:
        strength = np.linalg.norm(signal, axis=1)
        focus = strength > np.quantile(strength, .75)
    require(focus.sum() >= 32 and (~focus).sum() >= 32, "Insufficient focus or control inputs")
    threshold = np.partition(logits, -TOP, axis=1)[:, -TOP]
    gap = np.clip(threshold-logits[:, slot]+.08, 0, 1)
    targets = [np.where(focus, gap, 0)]
    if labelled:
        # Distil a nonlinear teacher into one deployable BF16 row. Omit the
        # target slot so its own score cannot substitute for task evidence.
        from .neural import Population
        context = np.delete(logits, slot, axis=1)
        teacher = Population(context, focus.astype(int), size=16)
        probability = teacher.predict(context)[:, 1]
        targets.append(gap*focus*probability)
    updates = ridge(x, np.column_stack(targets).astype(np.float32), damping=.2)
    row = gate[slot]
    trials = []
    selected, best = row, (0., 0.)
    for method, delta in zip(("ridge", "neural"), updates.T):
        delta *= min(1., .08*rms(row)/max(rms(delta), 1e-12))
        for fraction in (1., .5, .25, .125):
            trial = bf_decode(bf_encode(row+fraction*delta))
            candidate = logits.copy()
            candidate[:, slot] = x @ trial
            stats = router_stats(ref, routes(candidate), slot, focus)
            trials.append(dict(method=method, step=fraction, **stats))
            score = (stats["taskGain"]-max(0, stats["controlGain"]), -stats["meanTV"])
            if not route_blocks(stats) and score > best:
                best, selected = score, trial
                if not labelled:
                    return selected, trials
    return selected, trials


def replay_score(stats, out):
    if out is None or stats["hits"] < LIMITS["minHits"]:
        return None
    # Local preservation only. It is possible for an unchanged model to score 100.
    return round(100*(.25*(1-stats["churn"])+.25*(1-stats["meanTV"])+
                      .25*max(0, 1-abs(out["rmsRatio"]-1))+.25*max(0, 1-out["relativeDrift"])), 2)


def simulate(artifact, folder, output, student=None, tune_router=False):
    m, original, candidate = patch(artifact)
    t = m["target"]
    meta, x, raw_gate = read_capture(folder, m)
    split = meta["split"]
    student_data = None
    receiver = decode(t, original)
    base = forward(x, receiver)
    proposal = decode(t, candidate)
    raw = forward(x, proposal)
    mentor = None
    if student:
        proposal, mentor, student_data = distill(student, m["report"], x, base, receiver, t, original, split)
    result, accepted, final_gate, _ = replay(m, original, receiver, base, raw, proposal, student_data,
                                             mentor, meta, x, raw_gate, tune_router)
    out = Path(output)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not result["blocks"]:
        if student:
            write_student(out/"student.safetensors", t, student_data)
        write_implant(out/"candidate.moeimplant", t, original, accepted, raw_gate, final_gate, result)
    result.pop("sampleHashes")
    (out/"simulation.json").write_bytes(canonical(result))
    return result


def replay(m, original, receiver, base, raw, proposal, student_data, mentor, meta, x, raw_gate, tune_router, *, proposal_outputs=None, search=False):
    """Shared, training-only stabilization and one final veto on the held-out set."""
    t = m["target"]
    student = student_data is not None
    gate = bf_decode(raw_gate).reshape(ROUTER_SIZE)
    split, slot = meta["split"], t["slot"]
    labels = None if meta["focus"] is None else np.asarray(meta["focus"])
    train_labels = None if labels is None else labels[:split]
    test_labels = None if labels is None else labels[split:]
    def partitioned_routes(matrix):
        return np.vstack((routes(x[:split] @ matrix.T), routes(x[split:] @ matrix.T)))
    proposed = (np.vstack((forward(x[:split], proposal), forward(x[split:], proposal)))
                if proposal_outputs is None else proposal_outputs)
    initial = partitioned_routes(gate)
    trials = []
    new_gate = gate.copy()
    if tune_router:
        new_gate[slot], trials = tune(x[:split], gate, slot, train_labels, proposed[:split])
    final_gate = bf_encode(new_gate)
    routed = initial if final_gate == raw_gate else partitioned_routes(new_gate)
    train_mask = routed[:split, slot] > 0
    test_mask = routed[split:, slot] > 0
    train_stats = router_stats(initial[:split], routed[:split], slot, train_labels)
    blocked = route_blocks(train_stats)
    accepted, attempts, control = None, [], {}
    if not blocked:
        accepted, attempts = stabilize(t, original, receiver, proposal, mentor, x, base, split, train_mask, search=search, control=control)
        if accepted is None:
            blocked.append("no safe training blend")
    # Held-out results can veto a proposal. Never search again on those rows.
    final = forward(x[split:], decode(t, accepted)) if accepted is not None else proposed[split:]
    ref = base[split:]
    rt = router_stats(initial[split:], routed[split:], slot, test_labels)
    stats = expert_stats(ref, final, test_mask)
    blocked += route_blocks(rt)+expert_blocks(stats)
    if final_gate != raw_gate and test_labels is not None and rt["taskGain"] <= max(0, rt["controlGain"]):
        blocked.append("router failed held-out task selectivity")
    changed = routed[split:, slot, None]*final-initial[split:, slot, None]*ref
    magnitude = np.linalg.norm(changed, axis=1)
    worst = [dict(id=meta["sampleIds"][split+i], delta=float(magnitude[i]))
             for i in np.argsort(-magnitude)[:5] if magnitude[i] > 0]
    hits = (initial[:split] > 0).sum(0)
    alternatives = sorted(range(256), key=lambda i: abs(hits[i]-split*TOP/256))
    from .channel_fusion import channel_blocks, compare_control
    comparison = compare_control(control, x[split:], mentor[split:] if mentor is not None else None,
                                 ref, final, test_mask, t)
    blocked.extend(channel_blocks(comparison))
    result = dict(schema="weightlab.simulation/1", layer=t["layer"], slot=slot,
                  source=m["report"]["source"]["repo"], revision=t["revision"], skill=m["report"]["skill"],
                  baselineId=m["baselineId"], parentId=m["candidateId"], sourceId=m["report"]["sourceId"],
                  originalId=combined_id(t, original, raw_gate), implantId=None,
                  captureSha256=sha(canonical(meta)), inputsSha256=meta["inputsSha256"],
                  sampleHashes=[sha(i.encode()) for i in meta["sampleIds"]],
                  kind=meta["kind"], trainRows=split, holdoutRows=len(x)-split,
                  mode="projected donor student" if student else "refit",
                  routerChanged=final_gate != raw_gate, routerTrials=trials,
                  routerObjective="frozen" if not tune_router else "task" if labels is not None else "response proxy",
                  trainRouter=train_stats, router=rt, limits=LIMITS, blends=attempts,
                  originalPatch=expert_stats(ref, raw[split:], initial[split:, slot] > 0),
                  proposal=expert_stats(ref, proposed[split:], test_mask), stabilized=stats if accepted else None,
                  alternatives=[dict(slot=i, trainHits=int(hits[i])) for i in alternatives[:5]],
                  largestSlotChanges=worst, blocks=list(dict.fromkeys(blocked)),
                  status="blocked" if blocked else "experimental",
                  replayScore=replay_score(rt, stats) if accepted else None, modelScore=None)
    if comparison:
        result["channelComparison"] = comparison
    # Diagnostics only. Never feed held-out associations back into route tuning or blend selection.
    if labels is not None and all(min(sum(v), len(v)-sum(v)) >= 32 for v in (train_labels, test_labels)):
        from .identification import identify
        result["expertMap"] = identify(routed > 0, ["Focus" if f else "Control" for f in labels],
                                       result["sampleHashes"], split, model=t["repo"], revision=t["revision"],
                                       layer=t["layer"], top=TOP, scope="forward")
        result["expertMap"]["gateSha256"] = sha(final_gate)
    if mentor is not None:
        target = mentor[split:]
        result["studentId"] = identity(t, student_data)
        result["teacherError"] = dict(original=relative(ref, target), student=relative(proposed[split:], target),
                                      final=relative(final, target) if accepted else None)
    if not blocked:
        result["implantId"] = combined_id(t, accepted, final_gate)
    return result, accepted, final_gate, final


def stabilize(t, original, receiver, proposal, mentor, x, base, split, train_mask, *, search=False, control=None):
    attempts = []
    accepted = None
    train_inputs = x[:split][train_mask]
    train_base = base[:split][train_mask]
    require(not search or mentor is not None, "Blend search needs a donor reference")
    best = float("inf")
    winner = best_weights = None
    # Select only on routed training inputs, before observing any holdout result.
    for fraction in ((.25, .125) if search else (1., .75, .5, .25, .125)):
        mixed = {k: (1-fraction)*receiver[k]+fraction*proposal[k] for k in ROLES}
        # Gate/up/down interact multiplicatively. A linear interpolation of
        # unrelated channels can collapse response energy. Calibrate each
        # packed blend independently on the routed training population.
        preview_bytes = encode(t, original, mixed)
        preview = decode(t, preview_bytes)
        trial = forward(train_inputs, preview, t["profile"])
        gain = np.clip(rms(train_base)/max(rms(trial), 1e-12), .5, 2)
        mixed["down"] = mixed["down"]*np.float32(gain)
        adjust = mentor is not None and fraction <= .25
        anchor = mixed["down"]
        if adjust:
            basis = features(x[:split], preview, t["profile"])
            # The ridge solve is linear in its targets. Reuse two directions for all strengths.
            if search:
                start = anchor + ridge(basis, base[:split] - basis @ anchor.T, damping=.1).T
                direction = ridge(basis, mentor[:split]-base[:split], damping=.1).T
        for share in ((.3, .45, .6) if search else (.3 if adjust else 0.,)):
            correction = 1.
            if adjust:
                if search:
                    mixed["down"] = start + np.float32(share)*direction
                else:
                    aim = .7*base[:split]+.3*mentor[:split]
                    mixed["down"] = anchor + ridge(basis, aim - basis @ anchor.T, damping=.1).T
                solved = decode(t, encode(t, preview_bytes, mixed, roles=("down",)))
                current = forward(train_inputs, solved, t["profile"])
                correction = np.clip(rms(train_base)/max(rms(current), 1e-12), .75, 1.5)
                mixed["down"] *= np.float32(correction)
            packed = encode(t, preview_bytes, mixed, roles=("down",))
            pred = forward(train_inputs, decode(t, packed), t["profile"])
            stats = expert_stats(train_base, pred, np.ones(len(pred), bool))
            trial = dict(blend=fraction, gain=float(gain), correction=float(correction), **stats)
            attempts.append(trial)
            blocks = expert_blocks(stats)
            if packed == original:
                blocks.append("no change")
            if search:
                loss = relative(pred, mentor[:split][train_mask])
                trial.update(donorShare=share, trainingError=loss, blocks=blocks, selected=False)
                if not blocks and loss < best:
                    best, winner, accepted = loss, trial, packed
                    best_weights = dict(mixed)
            elif not blocks:
                return packed, attempts
    if winner is not None:
        # Try one output-layer refit of the winning packed blend. All comparisons
        # below are on routed training examples. The holdout still has a single veto.
        from .refinement import refine
        share = winner["donorShare"]
        aim = (1-share)*base[:split]+share*mentor[:split]
        _, refined, update = refine(best_weights, x[:split], aim, t, original)
        if update and update["changedRows"]:
            pred = forward(train_inputs, decode(t, refined), t["profile"])
            stats = expert_stats(train_base, pred, np.ones(len(pred), bool))
            loss = relative(pred, mentor[:split][train_mask])
            blocks = expert_blocks(stats)
            if refined == original:
                blocks.append("no change")
            if stats["relativeDrift"] > winner["relativeDrift"]:
                blocks.append("refit increased training drift")
            trial = dict(winner, **stats, refinement=update, trainingError=loss, blocks=blocks)
            attempts.append(trial)
            if not blocks and loss < best:
                best, winner, accepted = loss, trial, refined
        # Keep a fixed incumbent. Candidate iteration order must never loosen the drift cap.
        from .channel_fusion import channel_candidates
        incumbent, control_weights = winner, accepted
        teacher = mentor[:split]
        current = forward(x[:split], decode(t, accepted), t["profile"])
        full_error = relative(current, teacher)
        # Minimize the product of the two errors (equivalent to geometric
        # mean). Each error must also improve independently vs the blend.
        routed_error = best
        best_joint = full_error * routed_error
        for packed, outputs, trial in channel_candidates(
                t, original, receiver, proposal, x[:split], base[:split], teacher, train_mask, incumbent):
            stats = expert_stats(base[:split], outputs, train_mask)
            blocks = expert_blocks(stats)
            loss = relative(outputs[train_mask], teacher[train_mask])
            overall = relative(outputs, teacher)
            if packed == original:
                blocks.append("no change")
            if stats["relativeDrift"] > incumbent["relativeDrift"]:
                blocks.append("channel mix increased routed training drift")
            if overall >= full_error:
                blocks.append("no overall training improvement")
            if loss >= routed_error:
                blocks.append("no routed training improvement")
            trial.update(**stats, trainingError=loss, allTrainingError=overall,
                         previousTrainingError=full_error, blocks=blocks)
            attempts.append(trial)
            if not blocks and loss * overall < best_joint:
                best_joint, winner, accepted = loss * overall, trial, packed
        if control is not None and "channels" in winner:
            control.update(packed=control_weights, channels=winner["channels"])
        winner["selected"] = True
    return accepted, attempts
