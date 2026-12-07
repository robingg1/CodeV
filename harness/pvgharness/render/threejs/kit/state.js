// pk.state(id) -> (t) -> value of a declared world state (shot_code/world_state.json, harness-owned).
import { world } from './core.js';
import { stateFn } from '/worldstate.js';

export function state(id) {
  const ws = world().worldState;
  if (!ws) throw new Error('pk.state: this production declares no world state');
  return stateFn(ws, id);
}
