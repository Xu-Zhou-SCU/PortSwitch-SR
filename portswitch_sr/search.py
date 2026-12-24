"""Symbolic search over a shared physical grammar, with no case-specific rules."""
import re
import numpy as np
from .physics import cost, depth, evaluate, op, terminals
from .calibration import calibrate
from .evolution import islands
from .refine import refine_windows


def pack(a):
    return int.from_bytes(np.packbits(a, bitorder='little').tobytes(), 'little')


def candidate_set(atoms, target, fit, steps, width, max_depth):
    """Bit-parallel Boolean refinement. Fit OR clauses and vetoes, never use validation here."""
    target &= fit
    atoms = [(bits & fit, e) for bits, e in atoms]
    atoms += [(fit ^ bits, op('not', e)) for bits, e in atoms]
    # Deduplicate on training truth tables, preferring the simpler expression.
    by_value = {bits: e for bits, e in sorted(atoms, key=lambda a: -cost(a[1]))}
    atoms = list(by_value.items())
    error = lambda a: (a ^ target).bit_count()
    current = min((0, fit, *by_value), key=lambda x: (error(x), cost(by_value.get(x, 0))))
    expr = 0 if current == 0 else 1 if current == fit else by_value[current]
    yield expr
    for _ in range(steps):
        if error(current) == 0:
            return
        initial_error = error(current)
        best = (initial_error, cost(expr))
        mutation = None
        for grow in [True, False]:
            # To add a clause, cover false negatives. To veto one, cover false positives.
            active = fit ^ current if grow else current
            positive = active & (target if grow else fit ^ target)
            if not positive:
                continue
            negative = active ^ positive
            frontier = [(active, None)]
            for level in range(4):
                ranked = {}
                for prefix, tree in frontier:
                    for bits, leaf in atoms:
                        clause = prefix & bits
                        if not clause or clause == prefix or clause in ranked:
                            continue
                        tp = (positive & clause).bit_count()
                        if not tp:
                            continue
                        fp = (negative & clause).bit_count()
                        branch = leaf if tree is None else op('and', tree, leaf)
                        # A clause that covers all remaining positives may need another literal.
                        ranked[clause] = (-(tp*tp)/(tp+fp), fp-tp, branch)
                        err = initial_error+fp-tp
                        if err > best[0]:
                            continue
                        if grow:
                            proposal = op('or', expr, branch) if current else branch
                        else:
                            proposal = op('and', expr, op('not', branch)) if current != fit else op('not', branch)
                        rank = (err, cost(proposal))
                        if rank < best and depth(proposal) <= max_depth:
                            mutation, best = (current ^ clause, proposal), rank
                top = sorted(ranked.items(), key=lambda p:p[1][:2])[:width]
                frontier = [(c, a[2]) for c, a in top]
                if not frontier or best[0] == 0:
                    break
        if mutation is None:
            return
        current, expr = mutation
        yield expr


def transform(expr, mapping):
    if isinstance(expr, str):
        return mapping.get(expr, expr)
    if isinstance(expr, tuple):
        return (expr[0], *(transform(x, mapping) for x in expr[1:]))
    return expr


def permute(names, spec, count):
    """Return simultaneous input and output substitution for a declared interchange."""
    order = spec['channels']
    if sorted(order) != list(range(1, count+1)):
        raise ValueError("Expected a one-based permutation")
    mapping = {}
    for name in names:
        m = re.fullmatch(r'(G|ice|vce|s)([1-9]\d*)(_prev\d*)?', name)
        if m:
            mapping[name] = m[1]+str(order[int(m[2])-1])+(m[3] or '')
        else:
            for a, b in spec.get('ports', {}).items():
                if name.startswith(a+'_prev'):
                    mapping[name] = b+name[len(a):]
    if set(mapping.get(name, name) for name in names) != set(names):
        raise ValueError("Permutation must preserve the input schema")
    from .duality import orient
    return orient(mapping, names, spec.get('reverse', ())), order


def fit(data, *, iterations=4, seed=42, steps=6, width=6, max_depth=24, residual_steps=0,
        parameters=None, symmetries=(), fraction=.2, blocks=10, tune=True, verbose=False,
        voltage_margin=False, edge_sampling=False, diverse=False, regression_cost=1, gap=0,
        x_min_gain=4, x_blocked=False, x_tail_steps=0, x_support=2, x_limited=False,
        x_hold='off', x_rails=None, x_span=4, x_diode='off', x_crossing=False, x_drive='off',
        x_series_order=0, x_envelope='off', x_event_support=4,
        x_band='off', x_decay='off', x_boundary=False,
        x_response='off', x_loop='off', x_leakage='off', x_weak_decay=False,
        x_rebalance=False, x_open_path=False, x_open_mode='base', x_path_response='off',
        x_series_trial='off', x_coupled='off', x_reconstruct=False, x_persistence='off',
        x_underflow='off', dual_atoms=False, relative_rates='off', role_pool='off',
        prune_roles='off', path_pairs='off', vi_order='off', link_modes='off', quant_roles='off',
        zero_guard='off', port_share='off', port_direction='off', mirror_training=False,
        mirror_phase='shared', crossing_policy='default'):
    """Fit only training traces, reserving chronological windows for validation."""
    if type(mirror_training) is not bool:
        raise ValueError("mirror_training must be a boolean")
    from .mirror import validate_phase
    validate_phase(mirror_phase, mirror_training, x_coupled)
    if mirror_training:
        from .mirror import augment
        data = augment(data, symmetries)
    if min(steps, iterations, residual_steps) < 0 or width < 1 or max_depth < 8:
        raise ValueError("Invalid search budget")
    if type(regression_cost) is not int or regression_cost < 1 or type(gap) is not int or gap < 0:
        raise ValueError("Expected integer regression_cost >= 1 and gap >= 0")
    if type(x_min_gain) is not int or x_min_gain < 1:
        raise ValueError("Expected integer x_min_gain >= 1")
    if (type(x_limited) is not bool or (x_limited and not x_blocked)
            or type(x_blocked) is not bool or type(x_tail_steps) is not int or x_tail_steps < 0
            or type(x_support) is not int or x_support < 2):
        raise ValueError("Use x_limited only with x_blocked, integer x_tail_steps >= 0 and x_support >= 2")
    if x_hold not in ('off', 'level', 'directional', 'agreement', 'weak', 'weak_limited'):
        raise ValueError("Unknown x_hold mode")
    from .diode import current_crossing, diode_hold, validate_diode, validate_crossing
    if type(x_crossing) is not bool:
        raise ValueError('x_crossing must be a boolean')
    validate_crossing(crossing_policy, x_crossing)
    from .drive import drive_scale, validate_drive
    from .envelope import envelope_x, validate_settings
    validate_settings(x_series_order, x_envelope, x_event_support)
    from .commutation import commutation_x, validate_commutation
    validate_commutation(x_band, x_decay, x_boundary)
    from .response import response_x, validate_response
    validate_response(x_response, x_loop, x_leakage, x_weak_decay, x_rebalance, x_open_path,
                      x_open_mode, x_path_response, x_series_trial, x_coupled)
    if type(x_reconstruct) is not bool:
        raise ValueError("x_reconstruct must be a boolean")
    from .persistence import release_factor
    release_factor(x_persistence)
    from .underflow import protect, validate_underflow
    validate_underflow(x_underflow)
    validate_drive(x_drive)
    validate_diode(x_diode)
    parameters = parameters or {}
    from .balance import balance_edges, validate_rails
    validate_rails(data.names, x_rails, x_span)
    from .role_pool import independent_winners, pool_roles, validate_pool
    validate_pool(role_pool, symmetries)
    from .port_share import balances, share_atoms, validate_share
    validate_share(port_share, role_pool, symmetries)
    from .port_direction import direction_atoms, validate_direction
    validate_direction(port_direction, role_pool, symmetries)
    from .vi_order import validate_vi, vi_atoms
    validate_vi(vi_order, role_pool, symmetries)
    from .link_modes import validate_link, link_atoms
    validate_link(link_modes, role_pool, symmetries)
    from .zero_guard import validate_zero
    validate_zero(zero_guard, x_underflow)
    from .quant_roles import calibrate_roles, validate_quant
    validate_quant(quant_roles, symmetries, x_underflow, parameters.get('eps_i', 0.))
    from .orbit_prune import prune, validate_pruning
    validate_pruning(prune_roles, symmetries)
    from .path_pairs import pair_paths, validate_paths
    validate_paths(path_pairs, symmetries)
    n = len(data.channels)
    valid = data.split(fraction, blocks)
    train = ~valid
    for lag in range(1, min(gap+1, len(valid))):
        train[lag:] &= ~(valid[:-lag] & (data.group[lag:] == data.group[:-lag]))
    if not train.any():
        raise ValueError("No training rows remain after the history gap")
    env = dict(zip(data.names, data.X.T))
    def bits(e):
        return pack(np.broadcast_to(evaluate(e, env), len(data.X)) > .5)
    atoms = [(bits(e), e) for e in terminals(data.names, n, **parameters) if depth(e) <= max_depth]
    if type(dual_atoms) is not bool:
        raise ValueError("dual_atoms must be a boolean")
    if dual_atoms:
        from .duality import paired_atoms
        orders = [permute(data.names, spec, n)[1] for spec in symmetries]
        atoms.extend((bits(e), e) for e in paired_atoms(data.names, orders) if depth(e) <= max_depth)
    if relative_rates != 'off':
        from .rates import rate_atoms
        orders = [permute(data.names, spec, n)[1] for spec in symmetries]
        with np.errstate(over='raise', invalid='raise'):
            atoms.extend((bits(e), e) for e in rate_atoms(data.names, orders, relative_rates)
                         if depth(e) <= max_depth)
    jobs = {}
    for j in range(n):
        gate = f'G{j+1}'
        enabled = env[gate] > 0 if gate in env else np.zeros(len(valid), bool)
        on = data.y[:,j] > 0
        for task, target, domain in [('on',on,np.ones_like(on)),('igbt',data.y[:,j] == 2, on & enabled)]:
            if not domain.any():
                continue
            rows = np.flatnonzero(domain & train)
            tr, va, truth = pack(domain & train), pack(domain & valid), pack(target)
            pool = {}
            def add(e, origin):
                if depth(e) <= max_depth:
                    pool.setdefault(e, origin)
            bank = atoms.copy()
            if tune:
                bank.extend((bits(e),e) for e in calibrate(env, rows, target) if depth(e) <= max_depth)
            if iterations and len(rows):
                rank = sorted(bank, key=lambda a: min(((a[0]^truth)&tr).bit_count(),
                                                      ((~a[0]^truth)&tr).bit_count()))
                if diverse:
                    seen = set()
                    top = []
                    for b, e in rank:
                        signature = min(b & tr, ~b & tr)
                        if signature and signature not in seen:
                            seen.add(signature)
                            top.append(e)
                        if len(top) == 16:
                            break
                else:
                    top = [e for _, e in rank[:16]]
                raw = [k for k in (gate, f'ice{j+1}_prev',f'vce{j+1}_prev','vfvd') if k in env]
                for e in islands(env, top+raw, target, rows, seed+j, iterations,
                                 edge_sampling=edge_sampling):
                    add(e, 'pysr')
                    if depth(e) <= max_depth:
                        bank.append((bits(e),e))
            for base in candidate_set(bank, truth, tr, steps, width, max_depth):
                add(base, 'boolean')
            if residual_steps:
                for e in refine_windows(base, env, rows, target, residual_steps, max_depth,
                                        min_gain=x_min_gain if task == 'on' else 4,
                                        voltage_margin=voltage_margin, regression_cost=regression_cost):
                    add(e, 'residual')
            if verbose:
                print(f"{data.channels[j]} {task}: {len(pool)} candidates", flush=True)
            jobs[j,task] = (tr, va, truth, pool)
    # Transfer expressions, not labels. Re-evaluate each transfer on the target channel.
    anchored = role_pool in ('anchor', 'orbit_anchor')
    anchors = independent_winners(jobs, bits) if anchored else None
    sources = {key:list(job[3]) for key,job in jobs.items()}
    for spec in symmetries:
        mapping, order = permute(data.names, spec, n)
        for (j, task), es in sources.items():
            # A dual conduction path need not use the same current carrier.
            if task != 'on' and (anchored or role_pool in ('conduction', 'compact')):
                continue
            dest = order[j]-1, task
            if dest in jobs:
                for e in es:
                    proposal = transform(e, mapping)
                    if depth(proposal) <= max_depth:
                        jobs[dest][3].setdefault(proposal, 'symmetry')

    if role_pool != 'off':
        mappings = [permute(data.names, spec, n) for spec in symmetries]
        if port_share != 'off':
            laws = balances(env, data.group, train, [m for m, _ in mappings])
            with np.errstate(over='raise', invalid='raise'):
                extras = [(bits(e), e) for e in share_atoms(laws, port_share)
                          if depth(e) <= max_depth]
            atoms.extend(extras)
        if vi_order != 'off':
            with np.errstate(over='raise', invalid='raise'):
                atoms.extend((bits(e), e) for e in vi_atoms(
                    data.names, [order for _, order in mappings], vi_order)
                    if depth(e) <= max_depth)
        pooled = pool_roles(jobs, mappings, bits, len(data.X), role_pool,
                            steps, width, max_depth, atoms, anchors=anchors)

        if link_modes != 'off':
            # Run a second beam to avoid displacing the original proposal.
            with np.errstate(over='raise', invalid='raise'):
                extra = [(bits(e), e) for e in link_atoms(
                    data.names, [order for _, order in mappings], x_rails, link_modes)
                         if depth(e) <= max_depth]
                linked = pool_roles(jobs, mappings, bits, len(data.X), role_pool,
                                    steps, width, max_depth, atoms+extra, shield=True)

        if port_direction != 'off':
            from .dual_ports import fit_ports
            # Infer the electrical frame after removing validation and its history gap.
            info = fit_ports({k: x[train] for k, x in env.items()}, data.group[train],
                             n, [m for m, _ in mappings])
            from .role_contrast import carrier_search, contrast_atoms
            generate = contrast_atoms if port_direction == 'contrast' else direction_atoms
            with np.errstate(over='raise', invalid='raise'):
                flow = [(bits(e), e) for e in generate(info) if depth(e) <= max_depth]
            directed = pool_roles(jobs, mappings, bits, len(data.X), role_pool,
                                  steps, width, max_depth, atoms+flow, shield=True)

    chosen, report = {}, {}
    for (j, task), (tr, va, truth, pool) in jobs.items():
        scores = []
        for e, source in pool.items():
            with np.errstate(over='raise', invalid='raise'):
                try:
                    diff = truth ^ bits(e)
                except FloatingPointError:
                    continue
            scores.append(dict(source=source, fit_errors=(diff&tr).bit_count(),
                               validation_errors=(diff&va).bit_count(), nodes=cost(e), expr=e))
        pareto = []
        for row in sorted(scores, key=lambda r:(r['nodes'],r['fit_errors'],r['validation_errors'])):
            if not pareto or row['fit_errors'] < pareto[-1]['fit_errors']:
                pareto.append(row)
        selected = min(pareto, key=lambda r:(r['validation_errors'] if va else r['fit_errors'],
                                             r['fit_errors'], r['nodes']))
        if role_pool != 'off' and task == 'on':
            selected, pooled_stats = pooled(j, selected)
            if link_modes != 'off':
                selected, decision = linked(j, selected)
                pooled_stats['link_modes'] = dict(atoms=len(extra), **decision)
            if port_direction != 'off':
                selected, decision = directed(j, selected)
                pooled_stats['port_direction'] = decision
        if port_direction == 'contrast' and task == 'igbt':
            selected, carrier = carrier_search(selected, atoms, flow, bits, truth, tr, va,
                                                steps, width, max_depth)
        chosen[j,task] = selected['expr']
        report[f'{data.channels[j]}.{task}'] = {
            "fit":tr.bit_count(),"validation":va.bit_count(),
            "selected":{k:v for k,v in selected.items() if k!='expr'},
            "counts":{s:list(pool.values()).count(s) for s in ('boolean','pysr','symmetry','residual')},
            "frontier":pareto}
        if role_pool != 'off' and task == 'on':
            report[f'{data.channels[j]}.on']['role_pool'] = pooled_stats
        if port_direction == 'contrast' and task == 'igbt':
            report[f'{data.channels[j]}.igbt']['carrier_contrast'] = carrier
    if path_pairs != 'off':
        changes, pairs = pair_paths(data, jobs, chosen, symmetries, path_pairs,
                                    steps, width, max_depth, train=train, valid=valid,
                                    rails=x_rails, support=x_support,
                                    eps_i=parameters.get('eps_i', 0.))
        report['path_pairs'] = dict(mode=path_pairs, pairs=pairs)
        for (j, task), expr in changes.items():
            chosen[j, task] = expr
            entry = report[f'{data.channels[j]}.{task}']
            tr, va, truth, _ = jobs[j, task]
            diff = truth ^ bits(expr)
            entry['before_pair'] = entry['selected']
            entry['selected'] = dict(source='path_pairs', nodes=cost(expr),
                                     fit_errors=(tr & diff).bit_count(),
                                     validation_errors=(va & diff).bit_count())
    refine = (x_blocked or x_tail_steps or x_hold != 'off' or x_rails is not None
              or x_diode != 'off' or x_crossing or x_drive != 'off'
              or x_envelope != 'off' or x_series_order)
    expressions, history = [], []
    for j in range(n):
        on, edits = chosen.get((j,'on'), 0), []
        if refine:
            from .guard import guard_x
            on, edits = guard_x(on, j+1, env, data.y[:, j] > 0, train, valid, blocked=x_blocked,
                                steps=x_tail_steps, support=x_support, max_depth=max_depth,
                                eps_u=parameters.get('eps_u', 0.), limited=x_limited, hold=x_hold,
                                eps_i=parameters.get('eps_i', 0.))
            if x_rails is not None:
                on, extra = balance_edges(on, j+1, env, data.y[:, j] > 0, train, valid,
                                          rails=x_rails, span=x_span, support=x_support,
                                          eps_i=parameters.get('eps_i', 0.), max_depth=max_depth)
                edits.extend(extra)
            if x_diode != 'off':
                on, extra = diode_hold(on, j+1, env, data.y[:, j] > 0, train, valid,
                                       mode=x_diode, support=x_support, max_depth=max_depth,
                                       eps_i=parameters.get('eps_i', 0.), eps_u=parameters.get('eps_u', 0.))
                edits.extend(extra)
            if x_crossing:
                on, extra = current_crossing(on, j+1, env, data.y[:, j] > 0, train, valid,
                                             support=x_support, max_depth=max_depth,
                                             eps_i=parameters.get('eps_i', 0.), policy=crossing_policy)
                edits.extend(extra)
            if x_drive != 'off':
                on, extra = drive_scale(on, j+1, env, data.y[:, j] > 0, train, valid,
                                        mode=x_drive, support=x_support, max_depth=max_depth,
                                        eps_i=parameters.get('eps_i', 0.), eps_u=parameters.get('eps_u', 0.))
                edits.extend(extra)
            if x_envelope != 'off':
                on, extra = envelope_x(on, j+1, env, data.y[:, j] > 0, train, valid,
                                       mode=x_envelope, support=x_event_support, span=x_span,
                                       rails=x_rails, eps_i=parameters.get('eps_i', 0.), max_depth=max_depth)
                edits.extend(extra)
        expressions.append(on)
        history.append(edits)
    if x_series_order:
        from .series import series_veto
        expressions, extra = series_veto(expressions, env, data.y > 0, data.group, train, valid,
                                         order=x_series_order, support=x_event_support,
                                         eps_i=parameters.get('eps_i', 0.), max_depth=max_depth)
        for edits, additions in zip(history, extra):
            edits.extend(additions)
    if x_band != 'off' or x_decay != 'off' or x_boundary:
        refine = True
        expressions, extra = commutation_x(
            expressions, env, data.y > 0, train, valid, band=x_band, decay=x_decay,
            boundary=x_boundary, rails=x_rails, support=x_support, groups=data.group, time=data.time,
            eps_i=parameters.get('eps_i', 0.), max_depth=max_depth)
        for edits, additions in zip(history, extra):
            edits.extend(additions)
    if (x_open_path or x_weak_decay or any(mode != 'off' for mode in
            (x_series_trial, x_path_response, x_response, x_loop, x_leakage))):
        refine = True
        expressions, extra = response_x(
            expressions, env, data.y > 0, data.group, train, valid, edge=x_response,
            loop=x_loop, leakage=x_leakage, weak=x_weak_decay, rails=x_rails,
            rebalance=x_rebalance, opened=x_open_path, support=x_support,
            open_mode=x_open_mode, path_response=x_path_response, series_trial=x_series_trial,
            event_support=x_event_support, eps_i=parameters.get('eps_i', 0.), max_depth=max_depth)
        for edits, additions in zip(history, extra):
            edits.extend(additions)
    if x_reconstruct:
        from .reconstruct import reconstruct
        refine = True
        expressions, extra = reconstruct(expressions, env, data.y > 0, data.group, train, valid,
                                         x_rails, parameters.get('eps_i', 0.), x_support, max_depth)
        for edits, additions in zip(history, extra):
            edits.extend(additions)
    if x_persistence != 'off':
        from .persistence import persist
        refine = True
        expressions, extra = persist(expressions, env, data.y > 0, train, valid,
                                     parameters.get('eps_i', 0.), x_support, max_depth, x_persistence)
        for edits, additions in zip(history, extra):
            edits.extend(additions)
    rules = []
    for j, (on, edits) in enumerate(zip(expressions, history)):
        path = chosen.get((j,'igbt'), 0)
        if refine:
            entry = report[f'{data.channels[j]}.on']
            entry['x_refinement'] = edits
            misses = (evaluate(on, env) > .5) != (data.y[:, j] > 0)
            entry['final_x'] = dict(fit_errors=int(np.count_nonzero(misses & train)),
                                    validation_errors=int(np.count_nonzero(misses & valid)),
                                    nodes=cost(on))
        # Projection: the switch may conduct through the diode without gate enablement.
        gate = f'G{j+1}'
        rules.append(op('mul',on,op('add',1,op('and',op('pos',gate),path)))
                     if gate in env and path != 0 else on)
    model = dict(format="portswitch-sr/1", inputs=data.names, channels=data.channels, rules=rules,
                state_codes={"off":0,"diode":1,"igbt":2},
                search=dict(iterations=iterations,seed=seed,steps=steps,width=width,
                            max_depth=max_depth,parameters=parameters,symmetries=symmetries,
                            fraction=fraction,blocks=blocks,tune=tune,residual_steps=residual_steps,
                            voltage_margin=voltage_margin,edge_sampling=edge_sampling,
                            diverse=diverse,regression_cost=regression_cost,gap=gap,
                            x_min_gain=x_min_gain, x_blocked=x_blocked,
                            x_tail_steps=x_tail_steps, x_support=x_support, x_limited=x_limited,
                            x_hold=x_hold, x_rails=x_rails, x_span=x_span, x_diode=x_diode,
                            x_crossing=x_crossing, x_drive=x_drive, x_series_order=x_series_order,
                            x_envelope=x_envelope, x_event_support=x_event_support,
                            x_band=x_band, x_decay=x_decay, x_boundary=x_boundary,
                            x_response=x_response, x_loop=x_loop, x_leakage=x_leakage,
                            x_weak_decay=x_weak_decay, x_rebalance=x_rebalance,
                            x_open_path=x_open_path, x_open_mode=x_open_mode,
                            x_path_response=x_path_response, x_series_trial=x_series_trial,
                            x_coupled=x_coupled, x_reconstruct=x_reconstruct,
                            x_persistence=x_persistence, x_underflow=x_underflow))
    if role_pool != 'off':
        model['search']['role_pool'] = role_pool
    if vi_order != 'off':
        model['search']['vi_order'] = vi_order
    if link_modes != 'off':
        model['search']['link_modes'] = link_modes
    if relative_rates != 'off':
        model['search']['relative_rates'] = relative_rates
    if dual_atoms:
        model['search']['dual_atoms'] = True
    if x_coupled != 'off':
        if not parameters.get('state_memory', True):
            report['coupled'] = dict(mode=x_coupled, abstained='State history disabled')
        else:
            from .modal import select_trials
            model, report['coupled'] = select_trials(model, data, fraction, x_coupled, x_persistence,
                                                     mirror_phase)
    overrides = None
    if quant_roles != 'off':
        orders = [permute(data.names, spec, n)[1] for spec in symmetries]
        overrides, report['quant_roles'] = calibrate_roles(
            env, orders, train, valid, parameters['eps_i'], x_support, quant_roles)
        model['search']['quant_roles'] = quant_roles
    if x_underflow != 'off':
        model, report['underflow'] = protect(model, env, train, valid,
                                              parameters.get('eps_i', 0.), x_support, x_underflow,
                                              overrides=overrides, zero_guard=zero_guard)
        if zero_guard != 'off':
            model['search']['zero_guard'] = zero_guard
    if path_pairs != 'off':
        model['search']['path_pairs'] = path_pairs
    if prune_roles != 'off':
        model, report['pruning'] = prune(model, data, symmetries, prune_roles)
        model['search']['prune_roles'] = prune_roles
    if port_direction != 'off':
        model['search']['port_direction'] = port_direction
        report['port_direction'] = dict(mode=port_direction, atoms=len(flow),
                                        pairs=info['pairs'], ranks=info['ranks'])
    if port_share != 'off':
        model['search']['port_share'] = port_share
        report['port_share'] = dict(mode=port_share, balances=laws, atoms=len(extras))
    if crossing_policy != 'default':
        model['search']['crossing_policy'] = crossing_policy
    if mirror_training:
        model['search']['mirror_training'] = True
        if mirror_phase != 'shared':
            model['search']['mirror_phase'] = mirror_phase
        report['mirror_training'] = dict(original_rows=len(data.X)//2, total_rows=len(data.X))
    return model, report
