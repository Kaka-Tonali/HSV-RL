from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class BatchedEnvStep:
    states: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    infos: dict[str, torch.Tensor]


@dataclass
class BatchedVehicleState:
    Time: torch.Tensor
    V: torch.Tensor
    Alpha: torch.Tensor
    Beta: torch.Tensor
    Mu: torch.Tensor
    Gamma: torch.Tensor
    Chi: torch.Tensor
    p: torch.Tensor
    q: torch.Tensor
    r: torch.Tensor
    X: torch.Tensor
    Y: torch.Tensor
    Z: torch.Tensor
    Ma: torch.Tensor
    rho: torch.Tensor

    def clone(self) -> "BatchedVehicleState":
        return BatchedVehicleState(
            Time=self.Time.clone(),
            V=self.V.clone(),
            Alpha=self.Alpha.clone(),
            Beta=self.Beta.clone(),
            Mu=self.Mu.clone(),
            Gamma=self.Gamma.clone(),
            Chi=self.Chi.clone(),
            p=self.p.clone(),
            q=self.q.clone(),
            r=self.r.clone(),
            X=self.X.clone(),
            Y=self.Y.clone(),
            Z=self.Z.clone(),
            Ma=self.Ma.clone(),
            rho=self.rho.clone(),
        )


def where_vehicle_state(mask: torch.Tensor, new: BatchedVehicleState, old: BatchedVehicleState) -> BatchedVehicleState:
    mask = mask.to(dtype=torch.bool)
    return BatchedVehicleState(
        Time=torch.where(mask, new.Time, old.Time),
        V=torch.where(mask, new.V, old.V),
        Alpha=torch.where(mask, new.Alpha, old.Alpha),
        Beta=torch.where(mask, new.Beta, old.Beta),
        Mu=torch.where(mask, new.Mu, old.Mu),
        Gamma=torch.where(mask, new.Gamma, old.Gamma),
        Chi=torch.where(mask, new.Chi, old.Chi),
        p=torch.where(mask, new.p, old.p),
        q=torch.where(mask, new.q, old.q),
        r=torch.where(mask, new.r, old.r),
        X=torch.where(mask, new.X, old.X),
        Y=torch.where(mask, new.Y, old.Y),
        Z=torch.where(mask, new.Z, old.Z),
        Ma=torch.where(mask, new.Ma, old.Ma),
        rho=torch.where(mask, new.rho, old.rho),
    )
